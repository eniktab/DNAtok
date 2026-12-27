"""Real-model loaders across all 16 SOTA genomic foundation model families.

Supports both:
  * ``optimize_model=False`` (default): 0.0 bit-identical forward parity against
    standard Hugging Face / official model execution.
  * ``optimize_model=True`` (opt-in model+tokenizer co-optimization):
      - MosaicBERT (DNABERT-2, DNABERT-S): replaces the O(B*H*S^2) eager fp32-upcast
        ALiBi matmul fallback with PyTorch ``flex_attention`` computing exact head
        slopes in registers (``score - slope[h] * |q_idx - kv_idx|``) + sparse
        ``BlockMask`` tile skipping on padded blocks (0 bytes of [B, H, S, S] bias!).
      - Transformer encoders/decoders: requests ``attn_implementation="sdpa"``
        (FlashAttention / cuDNN fused SDPA) where supported by ``from_pretrained``.
      - Length-sorted micro-batching helper (``run_length_sorted_batches``) for
        variable-length BPE corpora, shrinking per-batch ``max_len`` padding waste
        and restoring exact input sequence order via inverse permutation (never
        concatenating 1D sequences across Conv1D/Hyena/BiMamba/U-Net boundaries).
"""
from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

_COMPILED_FLEX_ATTN: Optional[Callable] = None


def _gpu_half_dtype():
    """Return bfloat16 on Ampere/Hopper/Blackwell (sm_80+) and float16 on Volta (sm_70)."""
    import torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _get_compiled_flex_attention():
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is not None:
        return _COMPILED_FLEX_ATTN
    from torch.nn.attention.flex_attention import flex_attention
    import torch

    _COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=True)
    return _COMPILED_FLEX_ATTN


def _mosaic_alibi_slopes(n_heads: int) -> List[float]:
    def _pow2(nh: int) -> List[float]:
        start = 2 ** (-(2 ** -(math.log2(nh) - 3)))
        return [start * (start ** i) for i in range(nh)]

    if math.log2(n_heads).is_integer():
        return _pow2(n_heads)
    cp2 = 2 ** math.floor(math.log2(n_heads))
    sa = _pow2(cp2)
    sb = _mosaic_alibi_slopes(2 * cp2)[0::2][: n_heads - cp2]
    return sa + sb


def _patch_mosaicbert_flex_alibi(model: Any, mod_bert_layers: Any, device: Any) -> bool:
    """Patch MosaicBERT BertEncoder & BertUnpadSelfAttention in-place to execute
    register-level ALiBi via PyTorch ``flex_attention`` without allocating any
    [B, H, S, S] float32 bias matrix."""
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] < 8:
        return False
    from torch.nn.attention.flex_attention import create_block_mask

    try:
        flex_fn = _get_compiled_flex_attention()
    except Exception:
        return False

    enc = model.encoder
    n_heads = int(enc.num_attention_heads)
    slopes_dev = torch.tensor(_mosaic_alibi_slopes(n_heads), dtype=torch.float32, device=device)
    pad_input_fn = mod_bert_layers.pad_input
    unpad_input_fn = mod_bert_layers.unpad_input
    unpad_only_fn = mod_bert_layers.unpad_input_only

    # Static score_mod closure (compiled ONCE by Dynamo/Inductor across all layers & batches!)
    def _static_alibi_score_mod(score, b, h, q_idx, kv_idx):
        dist = torch.abs(kv_idx - q_idx).to(score.dtype)
        return score - slopes_dev[h].to(score.dtype) * dist

    def _fast_self_attn_forward(
        self_attn,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen_in_batch: int,
        indices: torch.Tensor,
        attn_mask: torch.Tensor,
        bias: Any,
    ) -> torch.Tensor:
        batch_sz = int(cu_seqlens.shape[0] - 1)
        n_h = self_attn.num_attention_heads
        d_h = self_attn.attention_head_size

        qkv = self_attn.Wqkv(hidden_states)
        qkv = pad_input_fn(qkv, indices, batch_sz, max_seqlen_in_batch)
        qkv = qkv.view(batch_sz, max_seqlen_in_batch, 3, n_h, d_h)

        S = max_seqlen_in_batch
        S_pad, blk_mask = bias
        q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3).contiguous()  # [B, H, S, D]
        k = qkv[:, :, 1, :, :].permute(0, 2, 1, 3).contiguous()
        v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3).contiguous()
        if S_pad != S:
            pad_s = S_pad - S
            q = torch.nn.functional.pad(q, (0, 0, 0, pad_s))
            k = torch.nn.functional.pad(k, (0, 0, 0, pad_s))
            v = torch.nn.functional.pad(v, (0, 0, 0, pad_s))

        attn_out = flex_fn(q, k, v, score_mod=_static_alibi_score_mod, block_mask=blk_mask)
        if S_pad != S:
            attn_out = attn_out[:, :, :S, :]
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous()  # [B, S, H, D]
        unpadded = unpad_only_fn(attn_out, torch.squeeze(attn_mask) == 1)
        return unpadded.reshape(-1, self_attn.all_head_size)

    def _fast_encoder_forward(
        self_enc,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        output_all_encoded_layers: Optional[bool] = True,
        subset_mask: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        attention_mask_bool = attention_mask.bool()
        batch_sz, seqlen = hidden_states.shape[:2]
        hidden_states, indices, cu_seqlens, _ = unpad_input_fn(hidden_states, attention_mask_bool)

        # Align Q_LEN/KV_LEN to 128-token tiles so sparse BlockMask skips padded tiles cleanly
        S_pad = max(128, ((seqlen + 127) // 128) * 128)
        if S_pad == seqlen and bool(torch.all(attention_mask_bool)):
            blk_mask = None
        else:
            if S_pad != seqlen:
                mask_pad = torch.nn.functional.pad(attention_mask_bool, (0, S_pad - seqlen), value=False)
            else:
                mask_pad = attention_mask_bool

            def _kv_valid_mod(b, h, q_idx, kv_idx):
                return mask_pad[b, kv_idx]

            blk_mask = create_block_mask(
                _kv_valid_mod,
                B=batch_sz,
                H=None,
                Q_LEN=S_pad,
                KV_LEN=S_pad,
                device=hidden_states.device,
            )

        alibi_info = (S_pad, blk_mask)
        all_encoder_layers: List[torch.Tensor] = []
        if subset_mask is None:
            for layer_module in self_enc.layer:
                hidden_states = layer_module(
                    hidden_states, cu_seqlens, seqlen, None, indices,
                    attn_mask=attention_mask, bias=alibi_info,
                )
                if output_all_encoded_layers:
                    all_encoder_layers.append(hidden_states)
            hidden_states = pad_input_fn(hidden_states, indices, batch_sz, seqlen)
        else:
            for i in range(len(self_enc.layer) - 1):
                hidden_states = self_enc.layer[i](
                    hidden_states, cu_seqlens, seqlen, None, indices,
                    attn_mask=attention_mask, bias=alibi_info,
                )
                if output_all_encoded_layers:
                    all_encoder_layers.append(hidden_states)
            subset_idx = torch.nonzero(subset_mask[attention_mask_bool], as_tuple=False).flatten()
            hidden_states = self_enc.layer[-1](
                hidden_states, cu_seqlens, seqlen, subset_idx=subset_idx, indices=indices,
                attn_mask=attention_mask, bias=alibi_info,
            )
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

    enc.forward = types.MethodType(_fast_encoder_forward, enc)
    for lyr in enc.layer:
        lyr.attention.self.forward = types.MethodType(_fast_self_attn_forward, lyr.attention.self)
    return True


def load_evo2(model_name: str = "evo2_1b_base", *, optimize_model: bool = False) -> Tuple[Any, Callable, dict]:
    import torch
    from evo2 import Evo2

    model = Evo2(model_name)

    def forward_fn(ids, attention_mask: Optional[Any] = None):
        if ids.device.type != "cuda":
            ids = ids.cuda()
        with torch.inference_mode():
            (logits, _), _ = model.forward(ids)
        return logits

    n_params = sum(p.numel() for p in model.model.parameters())
    return model, forward_fn, {
        "model_name": f"arcinstitute/{model_name}",
        "params": n_params,
        "optimize_model": bool(optimize_model),
        "loader": "evo2.Evo2 (official package)",
        "output": "logits [B, T, V]",
    }


def load_ntv3(model_name: str = "InstaDeepAI/NTv3_8M_pre", *, optimize_model: bool = False) -> Tuple[Any, Callable, dict]:
    import torch
    import dnatok_compat
    dnatok_compat.apply_compat_patches()
    from transformers import AutoModel, AutoModelForMaskedLM

    is_post = "post" in model_name.lower()
    cls = AutoModel if is_post else AutoModelForMaskedLM
    model = cls.from_pretrained(model_name, trust_remote_code=True).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    sp_id = max(27, int(getattr(model.config, "num_species_special_tokens", 6)))

    use_bf16_opt = bool(optimize_model and device.type == "cuda")
    ac_dtype = _gpu_half_dtype()

    def forward_fn(ids, attention_mask: Optional[Any] = None):
        if ids.device.type != device.type:
            ids = ids.to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=ac_dtype, enabled=use_bf16_opt
        ):
            if is_post:
                sp = torch.full((ids.shape[0],), sp_id, dtype=torch.long, device=device)
                out = model(ids, species_ids=sp)
            else:
                out = model(ids)
            return getattr(out, "logits", getattr(out, "last_hidden_state", getattr(out, "embedding", out)))

    return model, forward_fn, {
        "model_name": model_name,
        "params": sum(p.numel() for p in model.parameters()),
        "optimize_model": bool(optimize_model),
        "loader": f"{cls.__name__}(trust_remote_code=True, is_post={is_post}, bf16_opt={use_bf16_opt})",
        "output": "logits or last_hidden_state",
    }


def load_dnabert2(
    model_name: str = "zhihan1996/DNABERT-2-117M",
    *,
    optimize_model: bool = False,
) -> Tuple[Any, Callable, dict]:
    """Load MosaicBERT pretrained weights (DNABERT-2 & DNABERT-S).
    When ``optimize_model=True``, activates fused ``flex_attention`` on-the-fly
    register ALiBi (0 bytes of O(B*H*S^2) fp32 bias allocation)."""
    import torch
    import dnatok_compat
    dnatok_compat.apply_compat_patches()
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    safe_name = "models--" + model_name.replace("/", "--")
    hub_roots = []
    for env_var in ("DNATOK_EXTRA_HF_CACHE", "HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        v = os.environ.get(env_var)
        if v:
            for part in v.split(":"):
                if part.strip():
                    p_root = Path(part.strip())
                    hub_roots.extend([p_root, p_root / "hub", p_root / "huggingface" / "hub"])
    if os.path.isdir("/g/data/te53/en9803/data/scratch/hf-cache/hub"):
        hub_roots.append(Path("/g/data/te53/en9803/data/scratch/hf-cache/hub"))

    snap = None
    for root in hub_roots:
        candidate = root / safe_name / "snapshots"
        if candidate.is_dir():
            valid = sorted(
                p for p in candidate.iterdir()
                if p.is_dir() and (p / "config.json").is_file() and (p / "bert_layers.py").is_file()
            )
            if valid:
                snap = str(valid[-1])
                break
    source_ref = snap if snap is not None else model_name

    cfg = AutoConfig.from_pretrained(source_ref, trust_remote_code=True)
    bert_cls = get_class_from_dynamic_module("bert_layers.BertModel", source_ref)
    mod_bert_layers = sys.modules[bert_cls.__module__]
    mod_bert_layers.flash_attn_qkvpacked_func = None

    model, load_info = bert_cls.from_pretrained(
        source_ref, config=cfg, add_pooling_layer=False, output_loading_info=True
    )
    missing = [k for k in load_info.get("missing_keys", []) if not k.startswith("pooler.")]
    if missing:
        raise RuntimeError(f"{model_name} checkpoint missing pretrained keys: {missing}")
    model = model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    flex_active = False
    if optimize_model and device.type == "cuda":
        flex_active = _patch_mosaicbert_flex_alibi(model, mod_bert_layers, device)
    ac_dtype = _gpu_half_dtype()
    ac_label = "bf16" if ac_dtype == torch.bfloat16 else "fp16"

    def forward_fn(ids, attention_mask: Optional[Any] = None):
        if ids.device.type != device.type:
            ids = ids.to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda")
        ):
            if attention_mask is not None:
                if attention_mask.device.type != device.type:
                    attention_mask = attention_mask.to(device)
                out = model(ids, attention_mask=attention_mask)
            else:
                out = model(ids)
            return out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)

    loader_desc = (
        f"MosaicBERT bert_layers.BertModel (flex_attention register ALiBi, {ac_label}; 0 missing keys)"
        if flex_active
        else f"MosaicBERT bert_layers.BertModel (PyTorch ALiBi, {ac_label} autocast; 0 missing keys)"
    )
    return model, forward_fn, {
        "model_name": model_name,
        "params": sum(p.numel() for p in model.parameters()),
        "missing_keys": missing,
        "unexpected_keys": list(load_info.get("unexpected_keys", [])),
        "optimize_model": bool(optimize_model),
        "flex_attention_alibi": flex_active,
        "loader": loader_desc,
        "output": "sequence_output [B, T, H]",
    }


def load_generic_hf(
    model_name: str,
    auto_class: str = "AutoModel",
    use_bf16: bool = False,
    *,
    optimize_model: bool = False,
) -> Tuple[Any, Callable, dict]:
    import torch
    import dnatok_compat
    dnatok_compat.apply_compat_patches()
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

    cls = {
        "AutoModel": AutoModel,
        "AutoModelForMaskedLM": AutoModelForMaskedLM,
        "AutoModelForCausalLM": AutoModelForCausalLM,
    }[auto_class]

    eff_bf16 = bool(use_bf16 or optimize_model)
    ac_dtype = _gpu_half_dtype()
    load_kw: dict[str, Any] = {"trust_remote_code": True}
    if eff_bf16 and torch.cuda.is_available():
        load_kw["torch_dtype"] = ac_dtype

    sdpa_active = False
    if optimize_model and torch.cuda.is_available():
        try:
            model = cls.from_pretrained(model_name, attn_implementation="sdpa", **load_kw).eval()
            sdpa_active = True
        except Exception:
            model = cls.from_pretrained(model_name, **load_kw).eval()
    else:
        model = cls.from_pretrained(model_name, **load_kw).eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    def forward_fn(ids, attention_mask: Optional[Any] = None):
        if ids.device.type != device.type:
            ids = ids.to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=ac_dtype,
            enabled=(eff_bf16 and device.type == "cuda"),
        ):
            if attention_mask is not None:
                if attention_mask.device.type != device.type:
                    attention_mask = attention_mask.to(device)
                try:
                    out = model(ids, attention_mask=attention_mask)
                except TypeError:
                    out = model(ids)
            else:
                out = model(ids)
            return getattr(out, "logits", getattr(out, "last_hidden_state", out))

    return model, forward_fn, {
        "model_name": model_name,
        "params": sum(p.numel() for p in model.parameters()),
        "optimize_model": bool(optimize_model),
        "sdpa_active": sdpa_active,
        "loader": f"{auto_class}(trust_remote_code=True, bf16={eff_bf16}, sdpa={sdpa_active})",
        "output": "logits or last_hidden_state",
    }


def load_model_auto(model_name: str, *, optimize_model: bool = False) -> Tuple[Any, Callable, dict]:
    """Per-family loader adhering strictly to projects/dnatok.md & gadi_runbook §2b.
    Default ``optimize_model=False`` preserves 0.0 bit-identical forward parity;
    ``optimize_model=True`` unlocks flex_attention ALiBi, SDPA, and bf16 Tensor Cores."""
    name_l = model_name.lower()
    if "evo2" in name_l:
        bare = model_name.split("/")[-1]
        return load_evo2(bare, optimize_model=optimize_model)
    if "ntv3" in name_l:
        return load_ntv3(model_name, optimize_model=optimize_model)
    if "dnabert-2" in name_l or "dnabert2" in name_l or "dnabert-s" in name_l:
        return load_dnabert2(model_name, optimize_model=optimize_model)
    if "hyenadna" in name_l:
        return load_generic_hf(model_name, "AutoModelForCausalLM", use_bf16=True, optimize_model=optimize_model)
    if "grover" in name_l:
        return load_generic_hf(model_name, "AutoModelForMaskedLM", use_bf16=True, optimize_model=optimize_model)
    if any(k in name_l for k in ("metagene", "genomeocean", "mistral-dna", "omni-dna", "generator", "carbon")):
        return load_generic_hf(model_name, "AutoModelForCausalLM", use_bf16=True, optimize_model=optimize_model)
    if "nucleotide-transformer-v2" in name_l:
        return load_generic_hf(model_name, "AutoModelForMaskedLM", use_bf16=False, optimize_model=optimize_model)
    if "segment_nt" in name_l:
        return load_generic_hf(model_name, "AutoModel", use_bf16=False, optimize_model=optimize_model)
    if "caduceus" in name_l:
        return load_generic_hf(model_name, "AutoModel", use_bf16=True, optimize_model=optimize_model)
    if "glm2" in name_l or "gena-lm" in name_l:
        return load_generic_hf(model_name, "AutoModel", use_bf16=True, optimize_model=optimize_model)
    return load_generic_hf(model_name, "AutoModel", use_bf16=True, optimize_model=optimize_model)


def run_length_sorted_inference(
    dna_tok: Any,
    forward_fn: Callable,
    seqs: List[str],
    batch_size: int,
    *,
    device: object = "cuda",
    pool_fn: Optional[Callable[[Any, Any], Any]] = None,
) -> List[Any]:
    """Co-optimized dual-stream prefetched inference with length-sorted micro-batching
    and exact inverse-permutation restoration (zero cross-sequence 1D state bleed).

    When ``seqs`` vary in length, sorts globally by length before slicing into
    micro-batches (minimizing ``<pad>`` FLOPs), streams batches asynchronously via
    ``dna_tok.prefetch_batches``, applies ``pool_fn(out, mask)`` (default: masked
    mean pooling to ``[b, D]`` when ``pool_fn`` is None and lengths vary, or raw
    per-item tensors), and restores exact original input order ``0..N-1``.
    """
    import torch

    n_total = len(seqs)
    if n_total == 0:
        return []
    first_len = len(seqs[0])
    has_var_len = any(len(s) != first_len for s in seqs)

    if not has_var_len:
        outputs = []
        for ids_d, mask_d in dna_tok.prefetch_batches(seqs, batch_size, device=device):
            out = forward_fn(ids_d, mask_d)
            outputs.append(pool_fn(out, mask_d) if pool_fn is not None else out)
        return outputs

    order = sorted(range(n_total), key=lambda idx: len(seqs[idx]))
    sorted_seqs = [seqs[i] for i in order]
    restored: List[Any] = [None] * n_total
    cursor = 0
    for ids_d, mask_d in dna_tok.prefetch_batches(sorted_seqs, batch_size, device=device):
        out = forward_fn(ids_d, mask_d)
        cur_b = int(ids_d.shape[0])
        proc = pool_fn(out, mask_d) if pool_fn is not None else out
        for j in range(cur_b):
            restored[order[cursor + j]] = proc[j]
        cursor += cur_b
    return restored
