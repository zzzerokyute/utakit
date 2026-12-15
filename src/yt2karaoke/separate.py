"""Split a mix into vocals and instrumental with the MIT Mel-Band RoFormer."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from yt2karaoke.song import INSTRUMENTAL_NAME, PLAYBACK_NAME, VOCALS_NAME

VOCAL_MODEL_REPO = "cstr/mel-band-roformer-vocals-GGUF"
VOCAL_MODEL_FILE = "mel-band-roformer-vocals-f16.gguf"

StemRunner = Callable[[Path, Path, Path], None]


def stem_output_names(playback_name: str) -> tuple[str, str]:
    stem = Path(playback_name).stem
    return f"{stem}_vocals.wav", f"{stem}_other.wav"


def ensure_stems(
    directory: Path,
    *,
    model_path: Path | None = None,
    runner: StemRunner | None = None,
) -> None:
    vocals = directory / VOCALS_NAME
    instrumental = directory / INSTRUMENTAL_NAME
    if vocals.is_file() and instrumental.is_file():
        return
    playback = directory / PLAYBACK_NAME
    if not playback.is_file():
        raise FileNotFoundError(f"missing {playback}")
    weights = model_path if model_path is not None else _download_weights()
    if runner is None:
        _run_crispasr(weights, playback, directory)
    else:
        runner(weights, playback, directory)
    vocal_name, other_name = stem_output_names(PLAYBACK_NAME)
    produced_vocals = directory / vocal_name
    produced_other = directory / other_name
    if not produced_vocals.is_file() or not produced_other.is_file():
        raise FileNotFoundError(f"separator did not write {vocal_name} and {other_name}")
    produced_vocals.replace(vocals)
    produced_other.replace(instrumental)


def _download_weights() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(VOCAL_MODEL_REPO, VOCAL_MODEL_FILE))


def resolve_crispasr() -> Path:
    found = shutil.which("crispasr")
    if found:
        return Path(found)
    mise = shutil.which("mise")
    if mise is None:
        raise FileNotFoundError("crispasr is not installed and mise is not on PATH")
    result = subprocess.run(
        [mise, "which", "crispasr"],
        check=False,
        capture_output=True,
        text=True,
    )
    path = result.stdout.strip()
    if result.returncode != 0 or not path:
        raise FileNotFoundError("crispasr is not installed. Run `mise install` in this project.")
    return Path(path)


def _run_crispasr(model_path: Path, playback: Path, directory: Path) -> None:
    binary = resolve_crispasr()
    subprocess.run(
        [str(binary), "--separate", "-m", str(model_path), "-f", str(playback)],
        cwd=directory,
        check=True,
    )
