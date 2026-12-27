import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def apply_importlib_patch(force: bool = True) -> None:
    """Opt-in legacy compatibility shim for environments with mismatched
    huggingface_hub >= 1.5 and older transformers.

    Disabled at import time via ``apply_importlib_patch(force=False)`` so
    importing DNAtok never mutates Python's global ``importlib.metadata`` hooks
    unless explicitly called via ``apply_importlib_patch()`` or requested via
    ``DNATOK_ENABLE_IMPORTLIB_PATCH=1``.
    """
    if not force and os.environ.get("DNATOK_ENABLE_IMPORTLIB_PATCH", "0") in ("0", "", "false"):
        return
    try:
        import importlib.metadata as md
        try:
            actual = md.version("huggingface_hub")
        except Exception:
            actual = None

        def _needs_clamp(v: Any) -> bool:
            if not isinstance(v, str):
                return False
            try:
                return int(v.split(".")[0]) >= 1
            except Exception:
                return False

        if _needs_clamp(actual):
            CLAMP = "0.35.1"
            _ov = md.version
            md.version = (
                lambda n: CLAMP
                if str(n).replace("_", "-").lower() == "huggingface-hub"
                else _ov(n)
            )
            _od = md.distribution

            def _pd(n: str):
                if str(n).replace("_", "-").lower() == "huggingface-hub":
                    class MockDist:
                        def __init__(self, d):
                            self._d = d
                            self.version = CLAMP

                        @property
                        def metadata(self):
                            return self._d.metadata

                        def __getattr__(self, k):
                            return getattr(self._d, k)

                    return MockDist(_od(n))
                return _od(n)

            md.distribution = _pd
    except Exception:
        pass


def _ensure_writable_hf_modules_cache() -> None:
    """When HF_HOME points to a read-only shared cache mount (e.g. Docker `:ro`
    or HPC `/g/data`), redirect dynamic `trust_remote_code` module staging into
    a per-user writable `/tmp` directory before `transformers` caches `HF_MODULES_CACHE`."""
    hf_home = os.environ.get("HF_HOME")
    if not hf_home or "HF_MODULES_CACHE" in os.environ:
        return
    mod_dir = os.path.join(hf_home, "modules")
    mod_writable = os.path.isdir(mod_dir) and os.access(mod_dir, os.W_OK)
    home_writable = (not os.path.exists(mod_dir)) and os.path.isdir(hf_home) and os.access(hf_home, os.W_OK)
    if not (mod_writable or home_writable):
        uid = os.geteuid() if hasattr(os, "geteuid") else 0
        fb = f"/tmp/dnatok-hf-modules-{uid}"
        os.makedirs(fb, exist_ok=True)
        os.environ["HF_MODULES_CACHE"] = fb
        try:
            import transformers.utils.hub as _tf_hub
            import transformers.dynamic_module_utils as _tf_dmu
            _tf_hub.HF_MODULES_CACHE = fb
            _tf_dmu.HF_MODULES_CACHE = fb
        except Exception:
            pass


_ensure_writable_hf_modules_cache()
apply_importlib_patch(force=False)

try:
    from transformers import PretrainedConfig, PreTrainedTokenizer, PreTrainedTokenizerFast
except ImportError:  # pragma: no cover - optional when running without transformers
    class PretrainedConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
    class PreTrainedTokenizer:  # type: ignore[no-redef]
        pass
    class PreTrainedTokenizerFast:  # type: ignore[no-redef]
        pass
def apply_transformers_backports() -> None:
    try:
        import transformers.modeling_utils as _tf_mu
        import transformers.pytorch_utils as _tf_pu
        for _sym in dir(_tf_pu):
            if not _sym.startswith("_") and not hasattr(_tf_mu, _sym):
                setattr(_tf_mu, _sym, getattr(_tf_pu, _sym))
    except Exception:
        pass


class Ntv3PreTrainedConfig(PretrainedConfig):
    model_type = "ntv3"

    def __init__(
        self,
        alphabet_size: int = 11,
        pad_token_id: int = 1,
        mask_token_id: int = 2,
        num_downsamples: int = 7,
        attention_heads: int = 8,
        key_size: int = 32,
        token_embed_dim: int = 16,
        conv_init_embed_dim: int = 256,
        embed_dim: int = 256,
        ffn_embed_dim: int = 1024,
        num_layers: int = 2,
        layer_norm_eps: float = 1e-5,
        num_hidden_layers_head: int = 0,
        use_skip_connection: bool = True,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.alphabet_size = alphabet_size
        self.mask_token_id = mask_token_id
        self.num_downsamples = num_downsamples
        self.attention_heads = attention_heads
        self.key_size = key_size
        self.token_embed_dim = token_embed_dim
        self.conv_init_embed_dim = conv_init_embed_dim
        self.embed_dim = embed_dim
        self.ffn_embed_dim = ffn_embed_dim
        self.num_layers = num_layers
        self.layer_norm_eps = layer_norm_eps
        self.num_hidden_layers_head = num_hidden_layers_head
        self.use_skip_connection = use_skip_connection

    @property
    def filter_list(self) -> list:
        return list(
            np.linspace(self.conv_init_embed_dim, self.embed_dim, self.num_downsamples + 1)
            .astype(int)
            .tolist()
        )


class _BaseNTv3Tokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "vocab.json"}
    model_input_names = ["input_ids"]

    def __init__(
        self,
        *,
        vocab_file: Optional[str],
        unk_token: str,
        pad_token: str,
        mask_token: str,
        **kwargs: Any,
    ) -> None:
        if vocab_file and os.path.isfile(vocab_file):
            with open(vocab_file, "r", encoding="utf-8") as h:
                loaded = json.load(h)
            self._token_to_id = (
                {str(k): int(v) for k, v in loaded.items()}
                if isinstance(loaded, dict)
                else {str(t): i for i, t in enumerate(loaded)}
            )
        else:
            self._token_to_id = {
                t: i
                for i, t in enumerate(
                    ["<unk>", "<pad>", "<mask>", "<cls>", "<eos>", "<bos>", "A", "T", "C", "G", "N"]
                )
            }
        self._id_to_token = {v: k for k, v in self._token_to_id.items()}
        super().__init__(unk_token=unk_token, pad_token=pad_token, mask_token=mask_token, **kwargs)

    def get_vocab(self):
        return dict(self._token_to_id)

    @property
    def vocab_size(self):
        return len(self._token_to_id)

    def _convert_token_to_id(self, token):
        return self._token_to_id.get(token, self._token_to_id.get(self.unk_token, 0))

    def _convert_id_to_token(self, idx):
        return self._id_to_token.get(idx, self.unk_token)

    def save_vocabulary(self, save_dir, prefix=None):
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, (f"{prefix}-" if prefix else "") + "vocab.json")
        with open(path, "w", encoding="utf-8") as h:
            json.dump(self._token_to_id, h, indent=2)
        return (path,)


class NTv3Tokenizer(_BaseNTv3Tokenizer):
    def __init__(self, vocab_file=None, **kwargs):
        kwargs.setdefault("unk_token", "<unk>")
        kwargs.setdefault("pad_token", "<pad>")
        kwargs.setdefault("mask_token", "<mask>")
        super().__init__(vocab_file=vocab_file, **kwargs)
        self._std = {"A", "T", "C", "G", "N"}

    def _tokenize(self, text):
        return [c.upper() if c.upper() in self._std else str(self.unk_token) for c in text]


class StripedHyena2Config(PretrainedConfig):
    """Stub config so AutoConfig recognises arcinstitute Evo2 checkpoints."""
    model_type = "stripedhyena2"

    def __init__(self, vocab_size=512, **kwargs):
        self.vocab_size = vocab_size
        super().__init__(**kwargs)


class Evo2ByteTokenizer:
    """Fair upstream-equivalent Evo2 / Vortex CharLevelTokenizer adapter.

    Uses ``np.frombuffer(text.encode('utf-8'), dtype=np.uint8)``—the exact
    vectorised implementation inside ``evo2.models.CharLevelTokenizer`` /
    ``vortex``—rather than a slow Python ``PreTrainedTokenizer`` character loop.
    """

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_size: int = 512, padding_side: str = "left", **kwargs):
        self._vocab_size = int(vocab_size)
        self.eod_id = 0
        self.eos_token_id = 0
        self.unk_token_id = 0
        self.pad_id = 1
        self.pad_token_id = 1
        self.padding_side = padding_side
        self.truncation_side = "right"
        self.model_max_length = 1_048_576
        self._vocab_dict = {chr(i): i for i in range(min(256, self._vocab_size))}

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def __len__(self) -> int:
        return self._vocab_size

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab_dict)

    def token_to_id(self, token: str) -> Optional[int]:
        if len(token) == 1 and ord(token) < self._vocab_size:
            return ord(token)
        return None

    def convert_tokens_to_ids(self, token: str) -> int:
        tid = self.token_to_id(token)
        return tid if tid is not None else self.unk_token_id

    def tokenize(self, text: str) -> List[int]:
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).tolist()

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs) -> List[int]:
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).tolist()

    def __call__(
        self,
        text,
        add_special_tokens: bool = False,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
        **kwargs,
    ):
        single = isinstance(text, str)
        seqs = [text] if single else list(text)
        arrs = [np.frombuffer(s.encode("utf-8"), dtype=np.uint8) for s in seqs]
        if truncation and max_length is not None:
            arrs = [a[:max_length] for a in arrs]

        if not padding and return_tensors is None:
            ids_list = [a.tolist() for a in arrs]
            return {"input_ids": ids_list[0] if single else ids_list}

        target_len = max((a.size for a in arrs), default=0)
        if padding == "max_length" and max_length is not None:
            target_len = max_length

        B = len(arrs)
        ids_np = np.full((B, target_len), self.pad_token_id, dtype=np.int64)
        mask_np = np.zeros((B, target_len), dtype=np.int64)
        for i, a in enumerate(arrs):
            n = min(a.size, target_len)
            if n > 0:
                if self.padding_side == "left":
                    ids_np[i, target_len - n:] = a[:n]
                    mask_np[i, target_len - n:] = 1
                else:
                    ids_np[i, :n] = a[:n]
                    mask_np[i, :n] = 1

        if return_tensors == "pt":
            return {
                "input_ids": torch.from_numpy(ids_np),
                "attention_mask": torch.from_numpy(mask_np),
            }
        ids_out = ids_np.tolist()
        mask_out = mask_np.tolist()
        return {
            "input_ids": ids_out[0] if single else ids_out,
            "attention_mask": mask_out[0] if single else mask_out,
        }


class CharTokenizer:
    """Fallback character-level tokenizer for HyenaDNA-like models."""

    def __init__(self, vocab=None):
        self.vocab = vocab or {"A": 7, "C": 8, "G": 9, "T": 10, "N": 11}
        self.unk_token_id = self.vocab.get("N", 11)
        self.pad_token_id = 0
        self.padding_side = "left"
        self.model_max_length = 32768

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    def __len__(self) -> int:
        return max(self.vocab.values(), default=11) + 1

    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            ids = [self.vocab.get(c.upper(), self.unk_token_id) for c in text]
            return {"input_ids": torch.tensor([ids])}
        all_ids = [[self.vocab.get(c.upper(), self.unk_token_id) for c in t] for t in text]
        if kwargs.get("padding"):
            ml = max((len(x) for x in all_ids), default=0)
            for x in all_ids:
                pad_n = ml - len(x)
                if pad_n > 0:
                    if self.padding_side == "left":
                        x[:0] = [self.pad_token_id] * pad_n
                    else:
                        x.extend([self.pad_token_id] * pad_n)
        if kwargs.get("return_tensors") == "pt":
            return {"input_ids": torch.tensor(all_ids, dtype=torch.long)}
        return {"input_ids": all_ids}

    def encode(self, text, **kwargs):
        if isinstance(text, str):
            return [self.vocab.get(c.upper(), self.unk_token_id) for c in text]
        return [[self.vocab.get(c.upper(), self.unk_token_id) for c in t] for t in text]


def apply_triton_patch() -> None:
    """GB10 / Blackwell (sm_121) Triton bring-up."""
    if not torch.cuda.is_available():
        return
    try:
        cap = torch.cuda.get_device_capability()
    except Exception:
        return

    if cap >= (12, 0):
        system_ptxas = "/usr/local/cuda/bin/ptxas"
        if os.path.exists(system_ptxas):
            os.environ.setdefault("TRITON_PTXAS_PATH", system_ptxas)
        arch = f"{cap[0]}.{cap[1]}+PTX"
        cur = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
        if arch not in cur:
            os.environ["TORCH_CUDA_ARCH_LIST"] = (cur + ";" + arch).strip(";") if cur else arch
        if os.environ.get("TRITON_OVERRIDE_ARCH"):
            os.environ.pop("TRITON_OVERRIDE_ARCH", None)


def register_transformers_classes() -> None:
    try:
        import transformers.dynamic_module_utils as dmu
        _orig_get_class = dmu.get_class_from_dynamic_module

        def _get_class_patched(class_ref, pretrained_model_name_or_path, **kwargs):
            cref = str(class_ref).lower()
            path_lower = str(pretrained_model_name_or_path).lower()
            is_ntv3_pre = ("ntv3" in cref) and ("post" not in cref) and ("conditioned" not in cref)
            if is_ntv3_pre and "token" in cref:
                return NTv3Tokenizer
            if is_ntv3_pre and "config" in cref:
                return Ntv3PreTrainedConfig
            if (
                "tokenizer" in cref
                and "ntv3" in path_lower
                and "post" not in path_lower
                and "conditioned" not in path_lower
            ):
                return PreTrainedTokenizerFast
            return _orig_get_class(class_ref, pretrained_model_name_or_path, **kwargs)

        dmu.get_class_from_dynamic_module = _get_class_patched
        for name, module in list(sys.modules.items()):
            if name.startswith("transformers.") and hasattr(module, "get_class_from_dynamic_module"):
                if getattr(module, "get_class_from_dynamic_module") is _orig_get_class:
                    setattr(module, "get_class_from_dynamic_module", _get_class_patched)
    except Exception:
        pass

    try:
        from transformers import AutoConfig, AutoTokenizer
        _NTV3_PRE_TYPES = {"ntv3", "ntv3_base_model"}

        def _resolve_offline_hf_repo_id(pretrained_model_name_or_path):
            if (
                not isinstance(pretrained_model_name_or_path, str)
                or "/" not in pretrained_model_name_or_path
                or os.path.exists(pretrained_model_name_or_path)
            ):
                return pretrained_model_name_or_path
            cache_dir_key = "models--" + pretrained_model_name_or_path.replace("/", "--")
            roots = []
            for env_k in ("DNATOK_MODEL_CACHE_DIR", "DNATOK_EXTRA_HF_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"):
                raw = os.environ.get(env_k, "")
                for part in raw.split(":"):
                    if part.strip():
                        roots.append(part.strip())
            for root in roots:
                for snaps in (
                    os.path.join(root, "hub", cache_dir_key, "snapshots"),
                    os.path.join(root, cache_dir_key, "snapshots"),
                ):
                    if not os.path.isdir(snaps):
                        continue
                    for cand_name in sorted(os.listdir(snaps), reverse=True):
                        cand_dir = os.path.join(snaps, cand_name)
                        if os.path.isdir(cand_dir) and (
                            os.path.isfile(os.path.join(cand_dir, "tokenizer_config.json"))
                            or os.path.isfile(os.path.join(cand_dir, "tokenizer.json"))
                            or os.path.isfile(os.path.join(cand_dir, "config.json"))
                        ):
                            return cand_dir
            return pretrained_model_name_or_path

        _orig_tok_from_pretrained = AutoTokenizer.from_pretrained
        _orig_cfg_from_pretrained = AutoConfig.from_pretrained

        def _tok_from_pretrained_patched(pretrained_model_name_or_path, *inputs, **kwargs):
            resolved = _resolve_offline_hf_repo_id(pretrained_model_name_or_path)
            if resolved != pretrained_model_name_or_path and os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true"):
                kwargs.setdefault("local_files_only", True)
            return _orig_tok_from_pretrained(resolved, *inputs, **kwargs)

        def _cfg_from_pretrained_patched(pretrained_model_name_or_path, *inputs, **kwargs):
            resolved = _resolve_offline_hf_repo_id(pretrained_model_name_or_path)
            if resolved != pretrained_model_name_or_path and os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true"):
                kwargs.setdefault("local_files_only", True)
            return _orig_cfg_from_pretrained(resolved, *inputs, **kwargs)

        AutoTokenizer.from_pretrained = _tok_from_pretrained_patched
        AutoConfig.from_pretrained = _cfg_from_pretrained_patched

        if hasattr(AutoConfig, "from_dict"):
            _orig_from_dict = AutoConfig.from_dict

            def _from_dict_patched(dict_obj, **kwargs):
                if dict_obj:
                    mt = dict_obj.get("model_type", "")
                    if mt in _NTV3_PRE_TYPES:
                        am = dict_obj.get("auto_map")
                        if isinstance(am, dict):
                            am.pop("AutoConfig", None)
                            if not am:
                                dict_obj.pop("auto_map", None)
                return _orig_from_dict(dict_obj, **kwargs)

            AutoConfig.from_dict = _from_dict_patched

        AutoConfig.register("ntv3", Ntv3PreTrainedConfig)
        AutoConfig.register("ntv3_base_model", Ntv3PreTrainedConfig)
        AutoTokenizer.register(
            Ntv3PreTrainedConfig,
            slow_tokenizer_class=NTv3Tokenizer,
            fast_tokenizer_class=PreTrainedTokenizerFast,
        )
        try:
            AutoConfig.register("stripedhyena2", StripedHyena2Config)
        except Exception:
            pass
    except Exception:
        pass


_COMPAT_PATCHES_APPLIED = False


def apply_compat_patches(*, include_importlib: bool = False) -> None:
    """Explicit opt-in model/tokenizer compatibility registration for legacy
    remote-code checkpoints (NTv3, StripedHyena-2, Blackwell Triton ptxas).

    Not executed automatically when importing ``dna_tokenizer`` so library
    consumers experience zero unexpected global ``transformers`` mutations.
    """
    global _COMPAT_PATCHES_APPLIED
    if include_importlib:
        apply_importlib_patch(force=True)
    if _COMPAT_PATCHES_APPLIED:
        return
    apply_triton_patch()
    apply_transformers_backports()
    register_transformers_classes()
    _COMPAT_PATCHES_APPLIED = True
    if os.environ.get("DNATOK_COMPAT_VERBOSE", "0") not in ("0", "", "false"):
        print("[INFO] DNAtok Offline Compatibility Patches Applied Successfully.")


if os.environ.get("DNATOK_AUTO_APPLY_COMPAT", "0") not in ("0", "", "false"):
    apply_compat_patches()
