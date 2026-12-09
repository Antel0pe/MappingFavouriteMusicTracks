# Mapping Favourite Music Tracks

Python project and Jupyter notebook workspace for exploring and quantifying what makes favourite music tracks feel "bopping."

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency and virtual environment management, plus `ffmpeg` for audio extraction.

```bash
uv sync
```

## Exportify → YouTube Music Audio Pipeline

All playlist CSVs, manifests, and downloaded audio live inside `data/`, which is gitignored and stays strictly local.

1. Export one or more Spotify playlists (e.g. `bops.csv` and `non_bops.csv`) from [Exportify](https://exportify.app/) into `data/playlists/`.
2. Match tracks against YouTube Music (album/song tracks preferred, scored by title, artist, and duration):
   ```bash
   uv run ingest-tracks match
   ```
   Review `data/manifest.csv` for any rows marked `match_status=review` or `missing` (you can manually edit `yt_video_id` in the CSV if needed — subsequent runs preserve manual edits).
3. Download audio for matched tracks into `data/audio/<spotify_id>.opus`:
   ```bash
   uv run ingest-tracks download
   ```
   Or run both steps together:
   ```bash
   uv run ingest-tracks sync
   ```
4. Check progress anytime:
   ```bash
   uv run ingest-tracks status
   ```

Useful flags:
- `--limit N` — test on the first `N` tracks
- `--only-high` — skip `review` matches during download
- `--format opus|m4a|wav|mp3` — choose output audio format (default: `opus`)
- `--cookies-from-browser chrome|firefox` — optional, if YouTube requests sign-in or you want Premium bitrates

## Listening & Annotating Tracks

Launch the local web audio player and moment/section annotator:

```bash
uv run annotate-tracks
```

Opens `http://127.0.0.1:8765` (use `--no-open` or `--port 8765` as needed) and saves all annotations locally to `data/annotations.json`.

**Keyboard shortcuts:**
- `Space` — Play / Pause
- `←` / `→` — Seek ±5s (`Shift + ←/→` for ±1s)
- `M` — Mark a **moment** at the current timestamp
- `S` — Start a **section** (press `S` again to end it; `Esc` to cancel)
- `A` — Jump to the most recent mark/section to type a note (`Enter` or `Esc` when done)
- `1`–`6` — Rate overall track tier (`1`=S, `2`=A, `3`=B, `4`=C, `5`=D, `6`=F; click active pill to clear)
- `[` / `]` — Previous / Next track

Load annotations and per-track tiers into pandas inside Jupyter:

```python
from mapping_favourite_music_tracks import load_annotations, load_track_tiers
anns_df = load_annotations()
tiers_df = load_track_tiers()
```

## Running Jupyter

```bash
uv run jupyter lab
```

Select the **Mapping Favourite Music Tracks** kernel (`.venv`) when running notebooks in `notebooks/`.
