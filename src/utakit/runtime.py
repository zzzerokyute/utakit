"""Cross-platform runtime detection for devices and external binaries."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def detect_torch_device(preferred: str | None = None) -> str:
    """Return the PyTorch device string honoring explicit overrides or hardware."""
    override = (preferred or os.environ.get("UTAKIT_DEVICE", "")).strip().lower()
    if override:
        return override
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detect_ct2_device(preferred: str | None = None) -> tuple[str, str]:
    """Return ``(device, compute_type)`` for CTranslate2 / faster-whisper."""
    compute_override = os.environ.get("UTAKIT_COMPUTE_TYPE", "").strip()
    override = (preferred or os.environ.get("UTAKIT_DEVICE", "")).strip().lower()

    if override:
        # CTranslate2 does not have an MPS backend; fall back to CPU if mps was requested.
        device = "cpu" if override == "mps" else override
        default_compute = "int8_float16" if device == "cuda" else "int8"
        return device, compute_override or default_compute

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", compute_override or "int8_float16"
    except Exception:
        pass
    return "cpu", compute_override or "int8"


def resolve_ffmpeg() -> Path:
    """Locate the ffmpeg executable via ``UTAKIT_FFMPEG`` or ``PATH``."""
    env_path = os.environ.get("UTAKIT_FFMPEG", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    raise FileNotFoundError("ffmpeg is not installed or not on PATH")


def check_environment() -> dict[str, object]:
    """Inspect external binaries and accelerator availability without raising."""
    from utakit.separate import resolve_crispasr

    ffmpeg_path: str | None = None
    ffmpeg_error: str | None = None
    try:
        ffmpeg_path = str(resolve_ffmpeg())
    except Exception as exc:
        ffmpeg_error = str(exc)

    crispasr_path: str | None = None
    crispasr_error: str | None = None
    try:
        crispasr_path = str(resolve_crispasr())
    except Exception as exc:
        crispasr_error = str(exc)

    cuda_available = False
    mps_available = False
    torch_device = "cpu"
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        mps_available = bool(torch.backends.mps.is_available())
        torch_device = detect_torch_device()
    except Exception:
        pass

    ct2_device, ct2_compute_type = detect_ct2_device()

    return {
        "ffmpeg": ffmpeg_path,
        "ffmpeg_available": ffmpeg_path is not None,
        "ffmpeg_error": ffmpeg_error,
        "crispasr": crispasr_path,
        "crispasr_available": crispasr_path is not None,
        "crispasr_error": crispasr_error,
        "torch_device": torch_device,
        "ct2_device": ct2_device,
        "ct2_compute_type": ct2_compute_type,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
    }
