"""Split a mix into vocals and instrumental with the MIT Mel-Band RoFormer."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from utakit.song import INSTRUMENTAL_NAME, PLAYBACK_NAME, VOCALS_NAME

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


def resolve_crispasr(start: Path | None = None) -> Path:
    env_path = os.environ.get("UTAKIT_CRISPASR", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    mise = shutil.which("mise")
    if mise is not None:
        for root in _mise_roots(start):
            result = subprocess.run(
                [mise, "which", "crispasr"],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )
            path = result.stdout.strip()
            if result.returncode == 0 and path:
                return Path(path)
    found = shutil.which("crispasr")
    if found:
        return Path(found)
    if mise is None:
        raise FileNotFoundError("crispasr is not installed and mise is not on PATH")
    raise FileNotFoundError("crispasr is not installed. Run `mise install` in this project.")


def _mise_roots(start: Path | None) -> tuple[Path, ...]:
    roots: list[Path] = []
    for origin in (start, Path.cwd()):
        if origin is None:
            continue
        for candidate in (origin, *origin.parents):
            if (candidate / "mise.toml").is_file() and candidate not in roots:
                roots.append(candidate)
                break
    return tuple(roots)


def _run_crispasr(model_path: Path, playback: Path, directory: Path) -> None:
    binary = resolve_crispasr(directory)
    song_dir = directory.resolve()
    subprocess.run(
        [
            str(binary),
            "--separate",
            "-m",
            str(model_path.resolve()),
            "-f",
            str(playback.resolve()),
            "--sep-output-dir",
            str(song_dir),
        ],
        cwd=song_dir,
        check=True,
    )
