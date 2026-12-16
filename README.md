<div align="center">

<img src="assets/readme-banner.png" alt="utakit — source-agnostic karaoke toolkit" width="100%" />

![Python 3.14+](https://img.shields.io/badge/Python-3.14%2B-3776AB?style=flat-square)
![TorchAudio MMS_FA](https://img.shields.io/badge/TorchAudio-MMS__FA-EE4C2C?style=flat-square)
![Mel-Band RoFormer](https://img.shields.io/badge/Mel--Band-RoFormer-111827?style=flat-square)
![faster-whisper](https://img.shields.io/badge/faster--whisper-large--v3--turbo-10B981?style=flat-square)
![MADLAD-400](https://img.shields.io/badge/MADLAD--400-3B--int8-F59E0B?style=flat-square)
![yt-dlp](https://img.shields.io/badge/yt--dlp-1000%2B_sources-FF0000?style=flat-square)

# utakit

<p>
  <b>Turn any song URL into separated stems, word-synced lyrics, romanization, translations, and karaoke subtitles.</b>
  Named after <i>uta</i> (歌, Japanese for song) + <i>kit</i>, <code>utakit</code> works with any <code>yt-dlp</code> source—YouTube, SoundCloud, Bilibili, NicoNico, Bandcamp, and more.
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#output-layout">Output Layout</a> ·
  <a href="#cli">CLI</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

</div>

---

## Overview

Transcribing vocals with ASR alone drops quiet or belted singing passages, splits CJK text into single-character shards, and drifts across instrumental pauses. `utakit` separates **what** is sung from **when** it is sung:

- **Multi-Source Audio & Stem Separation**: Downloads audio and metadata via `yt-dlp` from any supported site, then splits `vocals.wav` and `instrumental.wav` with Mel-Band RoFormer (`crispasr`).
- **Script- & Track-Verified Lyrics Acquisition**: Uses `--lyrics` if provided, otherwise samples a vocal-active slice for language detection, queries [LRCLIB](https://lrclib.net) while verifying track/artist match and native script (`ja`, `ko`, `zh`, etc.), strips credit metadata lines, and falls back to `faster-whisper` (hallucination-filtered + vocal-RMS gated + punctuation-aware ASR segmentation) when no reference lyrics exist.
- **CTC Forced Alignment**: Aligns every word directly against the 16 kHz mono vocal stem (`audio.16k.wav`) using `torchaudio` `MMS_FA` for monotonic, offset-invariant word timings without dropped verses.
- **Full-Line Contextual & Mixed-Script Romanization & IPA**: Resolves kanji and particles in full-line context with per-line script detection (`fugashi` + `unidic-lite` for Japanese Hepburn romaji + IPA, Revised Romanization for Korean, `pypinyin` for Chinese) while preserving accented Latin words (e.g., Japanese × English / French).
- **Deduplicated Line Translation**: Translates unique lines in batches via `madlad400-3b-mt-ct2-int8` with beam search and repetition penalties (`repetition_penalty=1.2`, `no_repeat_ngram_size=3`).
- **Stage-Cached & Export-Ready**: Skips completed downloads, stems, and alignments on re-runs, and exports Enhanced `.lrc`, `.ass` (`\k` karaoke sweep), and `.vtt`. Also powers the companion local-first desktop player [`kashi`](https://github.com/zzzerokyute/kashi).

## Architecture

```mermaid
flowchart LR
  URL["Media URL (yt-dlp)"] --> Audio["audio.wav + cover"]
  Audio --> Sep["Mel-Band RoFormer (crispasr)"]
  Sep --> Inst["instrumental.wav"]
  Sep --> Vox["vocals.wav -> audio.16k.wav"]
  Vox --> Lang["Language Detect"]
  Lang --> Acq{"Lyrics Source"}
  Acq -->|"--lyrics"| File["Local .txt / .lrc"]
  Acq -->|"default"| LRCLIB["LRCLIB (native script)"]
  Acq -->|"fallback"| ASR["faster-whisper + energy-gap recovery"]
  File --> Rom["Contextual Romanize & IPA"]
  LRCLIB --> Rom
  ASR --> Rom
  Rom --> CTC["MMS_FA CTC Forced Alignment"]
  Vox --> CTC
  CTC --> Trans["MADLAD-400 Line Translation"]
  Trans --> JSON["song.json (schema v2)"]
  JSON --> Exp["lyrics.lrc / lyrics.ass / lyrics.vtt"]
```

### Repository Layout

```text
src/utakit/
  cli.py         CLI entry point and stage-cached pipeline
  download.py    yt-dlp audio/metadata fetch, 16 kHz mono resample, cover download
  separate.py    Mel-Band RoFormer vocal/instrumental separation via crispasr
  lyrics.py      --lyrics parser, script-verified LRCLIB lookup, ASR segmentation
  transcribe.py  faster-whisper fallback, energy-gap recovery, timestamp cleanup
  romanize.py    Full-line contextual tokenization, Hepburn/Hangul/Pinyin, Japanese IPA
  align.py       TorchAudio MMS_FA CTC forced alignment + DP fallback
  translate.py   Deduplicated batched MADLAD-400 translation
  export.py      Enhanced LRC, ASS (\k karaoke sweep), and WebVTT exporters
  song.py        Song v2 dataclass, YouTube title/artist cleaning, JSON I/O
  eval.py        Benchmark harness against reference lyric/romaji/translation files
tests/           Unit tests for every pipeline stage
assets/          README banner artwork
```

## Output Layout

Each song is stored in `.data/<id>/`:

| File | Description |
| --- | --- |
| `song.json` | Schema v2 record: cleaned metadata, `lines` with `words`, `romanized`, `ipa`, and per-line `translation` |
| `audio.wav` | Original full mix |
| `vocals.wav` | Isolated vocal stem |
| `instrumental.wav` | Isolated instrumental stem (karaoke backing track) |
| `audio.16k.wav` | 16 kHz mono vocal stem used for CTC alignment and ASR |
| `cover.<ext>` | Track thumbnail |
| `lyrics.lrc`, `lyrics.ass`, `lyrics.vtt` | Optional karaoke subtitle exports generated via `--export` |

## CLI

```bash
uv run utakit URL [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--data-dir PATH` | `.data` | Root directory for song folders |
| `--force` | `false` | Rebuild the song folder even if already complete |
| `--translate-to LANG` | `None` | Target language code for line-by-line translation (e.g. `en`, `id`, `es`) |
| `--lyrics PATH` | `None` | Path to reference lyrics (`.txt` or `.lrc`), skipping LRCLIB and ASR |
| `--no-fetch-lyrics` | `false` | Disable LRCLIB lookup and force Whisper ASR fallback |
| `--export FORMATS` | `None` | Comma-separated subtitle exports: `lrc,ass,vtt` |

### Examples

```bash
# Default: auto-fetch native-script lyrics from LRCLIB, CTC-align, translate, and export
uv run utakit "https://www.youtube.com/watch?v=WHdGjadvqlM" --translate-to en --export lrc,ass,vtt

# Use a local reference lyrics file (supports [Verse]/[Chorus] sections and .lrc)
uv run utakit "https://www.youtube.com/watch?v=WHdGjadvqlM" --lyrics path/to/lyrics.txt --translate-to en --export ass

# Force pure Whisper ASR + CTC alignment without LRCLIB
uv run utakit "https://soundcloud.com/artist/track" --no-fetch-lyrics --export lrc,vtt
```

## Quick Start

### Prerequisites

- Python 3.14+ and `uv`
- `mise` (provides `ffmpeg` and `crispasr` via [mise.toml](mise.toml))

### Setup

```bash
mise install
uv sync
```

Run the unit test suite:

```bash
uv run python -m unittest discover -s tests -v
```

## Evaluation

Compare any generated song folder against reference `lyrics.txt`, `romanized.txt`, and `en.txt` files:

```bash
uv run python -m utakit.eval .data/<id> .data/test-lab/<name>
```

Reports lyric character similarity, uncovered vocal-energy gaps, zero-duration/non-monotonic/cross-pause timestamp anomalies, romanization similarity, and translation 3-gram repetition checks.

---

## Integration (Library, HTTP Service & Docker)

### Python Library API

```python
from pathlib import Path
from utakit import PipelineOptions, process_song

result = process_song(
    "https://www.youtube.com/watch?v=WHdGjadvqlM",
    PipelineOptions(
        data_dir=Path(".data"),
        translate_to="en",
        export_formats=("lrc", "ass", "vtt"),
    ),
    on_event=lambda e: print(e.stage, e.status),
)
print(result.song.title, result.record_path)
```

### HTTP / SSE Service

Install the optional server dependencies and start the API server:

```bash
uv sync --extra server
uv run utakit doctor
uv run utakit serve --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
| --- | --- |
| `GET /health` | Service status, `data_dir`, and `ffmpeg` / `crispasr` / device diagnostics |
| `POST /jobs` | Submit `{url, translate_to, lyrics_text, fetch_lyrics, export_formats, force}` → `202 {id, status}` |
| `GET /jobs` / `GET /jobs/{id}` | List jobs or inspect a job's status |
| `GET /jobs/{id}/events` | Server-Sent Events stream of pipeline stage updates |
| `GET /songs` / `GET /songs/{id}` | List processed songs or fetch `song.json` |
| `GET /songs/{id}/files/{filename}` | Download `vocals.wav`, `instrumental.wav`, `cover.*`, or exported subtitles |
| `POST /songs/{id}/export` | Generate `lrc` / `ass` / `vtt` exports on demand |

### Docker & GHCR

Multi-arch CPU (`latest`, `cpu`) and NVIDIA CUDA (`cuda`) images are built by [.github/workflows/docker.yml](.github/workflows/docker.yml) and published to GHCR. Mount `/data` for song outputs and `/cache` for HuggingFace / Torch / Whisper model weights:

```bash
# CPU (linux/amd64, linux/arm64)
docker run --rm -p 8000:8000 \
  -v "$(pwd)/.data:/data" \
  -v utakit-cache:/cache \
  ghcr.io/<owner>/utakit:latest

# NVIDIA CUDA (linux/amd64)
docker run --rm --gpus all -p 8000:8000 \
  -v "$(pwd)/.data:/data" \
  -v utakit-cache:/cache \
  ghcr.io/<owner>/utakit:cuda
```
