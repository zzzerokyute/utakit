# yt2karaoke

Download a YouTube or other yt-dlp URL, separate vocals, acquire & CTC force-align lyrics, romanize, translate, and export karaoke subtitles.

```
uv run yt2karaoke URL [--data-dir .data] [--force] [--translate-to en] [--lyrics path/to/lyrics.txt] [--no-fetch-lyrics] [--export lrc,ass,vtt]
```

Each song lands in `.data/<id>/`:

```
song.json          # schema_version=2: metadata + structured lines + word timings/romanization/ipa/translations
audio.wav          # original mix
vocals.wav         # separated vocal stem
instrumental.wav   # separated instrumental stem
audio.16k.wav      # 16 kHz mono vocal used for CTC alignment / ASR
cover.<ext>        # thumbnail
lyrics.{lrc,ass,vtt}  # optional karaoke exports via --export
```

## How It Works

1. **Lyrics Acquisition**: Uses `--lyrics` if provided, otherwise queries [LRCLIB](https://lrclib.net) (preferring synced lyrics), and falls back to `faster-whisper` (`vad_filter=False`, energy-gap recovery) when no lyrics are found or `--no-fetch-lyrics` is passed.
2. **Romanization & Tokenization**: Full-line contextual tokenization and human-readable romanization (`fugashi` + `unidic-lite` for Japanese Hepburn romaji + IPA, Revised Romanization for Korean, `pypinyin` for Chinese).
3. **CTC Forced Alignment**: Aligns lyric words directly to `audio.16k.wav` using `torchaudio` `MMS_FA` so verses are never dropped and timestamps stay monotonic.
4. **Translation**: Translates deduplicated lines in batches with `madlad400-3b-mt-ct2-int8` using beam search and repetition penalties.
5. **Evaluation**: Compare any song folder against reference files (`lyrics.txt`, `romanized.txt`, `en.txt`):

```
uv run python -m yt2karaoke.eval .data/<id> .data/test-lab/<name>
```

`ffmpeg` and `crispasr` come from `mise`. Run `mise install` once in this project.
