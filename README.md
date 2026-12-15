# yt2karaoke

Download a YouTube or other yt-dlp URL, keep the song info, and store a word transcript.

```
uv run yt2karaoke URL [--data-dir .data] [--force] [--translate-to en]
```

Each song lands in `.data/<id>/`:

```
song.json
audio.wav
vocals.wav
instrumental.wav
audio.16k.wav
cover.<ext>
```

`audio.16k.wav` is the vocal stem at 16 kHz mono, and that is what gets transcribed. `song.json` keeps the detected language, a phoneme on each lyric word, and any translations keyed by language. A finished folder is left alone on the next run. `--force` rebuilds it. `--translate-to` fills one target language. `ffmpeg` and `crispasr` come from `mise`. Run `mise install` once in this project.
