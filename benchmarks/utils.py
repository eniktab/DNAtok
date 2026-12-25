from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger("dnatok.bench")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def resolve_config_path(explicit: Optional[str], repo_root: Optional[Path] = None) -> tuple[Optional[Path], bool]:
    if explicit:
        return Path(explicit).expanduser(), True
    env = os.environ.get("DNATOK_CONFIG")
    if env:
        return Path(env).expanduser(), True
    if repo_root:
        candidate = repo_root / "dnatok_config.json"
        if candidate.exists():
            return candidate, False
    cwd_candidate = Path.cwd() / "dnatok_config.json"
    if cwd_candidate.exists():
        return cwd_candidate, False
    return None, False


def load_json_config(path: Optional[Path], required: bool = False) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        if required:
            raise
        return {}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in config file: {path}") from exc


def get_config_value(config: dict[str, Any], key: str) -> Optional[Any]:
    if not isinstance(config, dict):
        return None
    if key in config:
        return config.get(key)
    paths = config.get("paths")
    if isinstance(paths, dict):
        return paths.get(key)
    return None


def resolve_snapshot_dir(base_dir: Path) -> Optional[Path]:
    if not base_dir.exists():
        return None
    snapshots = base_dir / "snapshots"
    if snapshots.is_dir():
        ref = base_dir / "refs" / "main"
        if ref.exists():
            commit = ref.read_text().strip()
            candidate = snapshots / commit
            if candidate.exists():
                return candidate
        # fallback: newest snapshot by mtime
        entries = [p for p in snapshots.iterdir() if p.is_dir()]
        if entries:
            entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return entries[0]
    # already a snapshot dir
    if (base_dir / "config.json").exists() or (base_dir / "tokenizer.json").exists():
        return base_dir
    return None


def get_git_commit(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], 
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    return out.decode("utf-8").strip()


def get_device_name(device: str) -> Optional[str]:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine()


def collect_system_info(device: str, repo_root: Optional[Path] = None) -> dict[str, Any]:
    driver_version = None
    if torch.cuda.is_available():
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            dv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(dv, bytes):
                driver_version = dv.decode("utf-8", errors="ignore")
            else:
                driver_version = str(dv)
        except Exception:
            driver_version = None
    cudnn_version = None
    try:
        cudnn_version = torch.backends.cudnn.version()
    except Exception:
        cudnn_version = None
    info: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "device_name": get_device_name(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "driver_version": driver_version,
        "cudnn_version": cudnn_version,
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            info.update(
                {
                    "gpu": {
                        "name": props.name,
                        "total_memory": props.total_memory,
                        "multi_processor_count": props.multi_processor_count,
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                }
            )
        except Exception:
            pass
    info["cpu_count"] = os.cpu_count()
    if repo_root:
        info["git_commit"] = get_git_commit(repo_root)
    return info


class CpuMonitor:
    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._samples: list[dict[str, float]] = []
        self._running = False
        self._proc = None
        self._thread = None

    def _sample_loop(self) -> None:
        import threading

        try:
            import psutil
        except Exception:
            psutil = None

        if psutil:
            self._proc = psutil.Process(os.getpid())
            self._proc.cpu_percent(interval=None)
        else:
            self._proc = None

        while self._running:
            if psutil and self._proc:
                cpu = float(self._proc.cpu_percent(interval=None))
                rss = float(self._proc.memory_info().rss)
                self._samples.append({"cpu_percent": cpu, "rss": rss})
            time.sleep(self.interval_s)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        import threading

        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=self.interval_s * 2)
            self._thread = None

    def summary(self) -> dict[str, Optional[float]]:
        if not self._samples:
            return {"cpu_percent_avg": None, "cpu_percent_peak": None, "rss_peak": None}
        cpu_vals = [s["cpu_percent"] for s in self._samples]
        rss_vals = [s["rss"] for s in self._samples]
        return {
            "cpu_percent_avg": float(np.mean(cpu_vals)),
            "cpu_percent_peak": float(np.max(cpu_vals)),
            "rss_peak": float(np.max(rss_vals)),
        }


class GpuMonitor:
    def __init__(self, device_index: int = 0, interval_s: float = 0.1) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._samples: list[dict[str, float]] = []
        self._running = False
        self._thread = None
        self._nvml = None
        self._handle = None
        self._mem_supported = True
        self._mem_fallback = None
        self._mem_fallback_warned = False

    def _enable_cuda_mem_fallback(self, reason: str) -> None:
        if self._mem_fallback != "cuda":
            self._mem_fallback = "cuda"
            logger.info("%s; falling back to torch.cuda.mem_get_info for memory stats.", reason)

    def _init_nvml(self) -> None:
        try:
            import pynvml
        except Exception:
            self._enable_cuda_mem_fallback("NVML not available")
            return
        try:
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self._nvml = None
            self._handle = None
            self._enable_cuda_mem_fallback("NVML init failed")

    def _sample_cuda_mem(self) -> Optional[float]:
        if not torch.cuda.is_available():
            return None
        try:
            with torch.cuda.device(self.device_index):
                free_bytes, total_bytes = torch.cuda.mem_get_info()
            return float(total_bytes - free_bytes)
        except Exception:
            if not self._mem_fallback_warned:
                logger.info("CUDA mem_get_info unavailable; disabling memory stats.")
                self._mem_fallback_warned = True
            self._mem_fallback = None
            return None

    def _sample_loop(self) -> None:
        if self._nvml is None:
            self._init_nvml()
        while self._running:
            if self._nvml and self._handle:
                try:
                    util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                except Exception:
                    logger.warning("NVML sampling unsupported; disabling GPU monitor.")
                    self._nvml = None
                    self._handle = None
                    self._enable_cuda_mem_fallback("NVML utilization unsupported")
                    util = None
                mem_used = None
                if self._mem_supported:
                    try:
                        mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                        mem_used = float(mem.used)
                    except Exception:
                        self._mem_supported = False
                        self._enable_cuda_mem_fallback("NVML memory sampling unsupported")
                        mem_used = None
                if mem_used is None and self._mem_fallback == "cuda":
                    mem_used = self._sample_cuda_mem()
                sample = {}
                if util is not None:
                    sample["gpu_util"] = float(util.gpu)
                if mem_used is not None:
                    sample["mem_used"] = mem_used
                if sample:
                    self._samples.append(sample)
            elif self._mem_fallback == "cuda":
                mem_used = self._sample_cuda_mem()
                if mem_used is not None:
                    self._samples.append({"mem_used": mem_used})
            time.sleep(self.interval_s)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        import threading

        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=self.interval_s * 2)
            self._thread = None

    def summary(self) -> dict[str, Optional[float]]:
        if not self._samples:
            return {"gpu_util_avg": None, "gpu_util_peak": None, "mem_used_peak": None}
        util_vals = [s["gpu_util"] for s in self._samples if s.get("gpu_util") is not None]
        mem_vals = [s["mem_used"] for s in self._samples if s.get("mem_used") is not None]
        return {
            "gpu_util_avg": float(np.mean(util_vals)) if util_vals else None,
            "gpu_util_peak": float(np.max(util_vals)) if util_vals else None,
            "mem_used_peak": float(np.max(mem_vals)) if mem_vals else None,
        }
