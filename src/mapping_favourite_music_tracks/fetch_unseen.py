"""Fetch fresh unseen Indie Pop candidate tracks via YouTube Music, excluding all known Spotify tracks/artists."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

from ytmusicapi import YTMusic

from mapping_favourite_music_tracks.ingest import DEFAULT_DATA_DIR, DEFAULT_PLAYLISTS_DIR
from mapping_favourite_music_tracks.spotify_exports import (
    CSV_FIELDS,
    DEFAULT_ACCOUNT_DIR,
    DEFAULT_HISTORY_DIR,
    all_credited_artists,
    normalize_primary_artist,
)


def _norm_title(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _collect_known(
    account_dir: Path = DEFAULT_ACCOUNT_DIR,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    manifest_path: Path = DEFAULT_DATA_DIR / "manifest.csv",
) -> tuple[set[str], set[str]]:
    known_titles: set[str] = set()
    known_artists: set[str] = set()

    pl_fp = account_dir / "Playlist1.json"
    if pl_fp.exists():
        data = json.loads(pl_fp.read_text(encoding="utf-8"))
        for pl in data.get("playlists", []):
            for it in pl.get("items", []):
                tr = it.get("track") or {}
                t = _norm_title(tr.get("trackName") or "")
                a = tr.get("artistName") or ""
                if t:
                    known_titles.add(t)
                known_artists |= all_credited_artists(a)

    lib_fp = account_dir / "YourLibrary.json"
    if lib_fp.exists():
        lib = json.loads(lib_fp.read_text(encoding="utf-8"))
        for tr in lib.get("tracks", []):
            t = _norm_title(tr.get("track") or "")
            a = tr.get("artist") or ""
            if t:
                known_titles.add(t)
            known_artists |= all_credited_artists(a)

    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = _norm_title(row.get("track_name") or "")
                if t:
                    known_titles.add(t)
                known_artists |= all_credited_artists(row.get("artist_names") or "")

    for fp in sorted(glob.glob(str(history_dir / "Streaming_History_Audio_*.json"))):
        for e in json.loads(Path(fp).read_text(encoding="utf-8")):
            t = _norm_title(e.get("master_metadata_track_name") or "")
            if t:
                known_titles.add(t)
            a = e.get("master_metadata_album_artist_name") or ""
            if a:
                known_artists |= all_credited_artists(a)

    return known_titles, known_artists


def fetch_unseen_indie_pop(
    out_csv: Path = DEFAULT_PLAYLISTS_DIR / "indie_pop_unseen.csv",
    *,
    max_tracks: int = 50,
    queries: tuple[str, ...] = ("indie pop 2025", "indie pop mix", "upbeat indie pop"),
) -> dict[str, object]:
    known_titles, known_artists = _collect_known()
    print(f"Excluding {len(known_titles)} known titles and {len(known_artists)} known artists from Spotify + manifest")

    yt = YTMusic()
    noise_re = re.compile(r"\b(?:remix|live|karaoke|instrumental|sped up|slowed|nightcore|acoustic|cover)\b", re.I)

    rows: list[dict[str, str]] = []
    seen_primary: set[str] = set()
    seen_titles: set[str] = set()
    source_playlists: list[str] = []

    for q in queries:
        if len(rows) >= max_tracks:
            break
        try:
            pls = yt.search(q, filter="playlists", limit=4)
        except Exception as exc:
            print(f"Search error for {q!r}: {exc}")
            continue
        for pl in pls:
            if len(rows) >= max_tracks:
                break
            bid = pl.get("browseId")
            if not bid:
                continue
            try:
                pdata = yt.get_playlist(bid, limit=80)
            except Exception:
                continue
            source_playlists.append(str(pdata.get("title") or bid))
            for tr in pdata.get("tracks") or []:
                if len(rows) >= max_tracks:
                    break
                title = str(tr.get("title") or "").strip()
                arts = [str(a.get("name") or "").strip() for a in (tr.get("artists") or []) if a.get("name")]
                artist_str = ", ".join(arts)
                if not title or not artist_str or noise_re.search(title):
                    continue
                tn = _norm_title(title)
                if not tn or tn in known_titles or tn in seen_titles:
                    continue
                cred = all_credited_artists(artist_str)
                if not cred or (cred & known_artists):
                    continue
                pa = normalize_primary_artist(artist_str)
                if not pa or pa in seen_primary:
                    continue
                dur_s = tr.get("duration_seconds")
                if dur_s is not None and not (110 <= float(dur_s) <= 300):
                    continue
                vid = str(tr.get("videoId") or "")
                alb = (tr.get("album") or {}).get("name") if isinstance(tr.get("album"), dict) else ""
                seen_titles.add(tn)
                seen_primary.add(pa)
                rows.append({
                    "Track URI": f"ytm:track:{vid}" if vid else "",
                    "Track Name": title,
                    "Artist Name(s)": artist_str,
                    "Album Name": str(alb or ""),
                    "Release Date": "",
                    "Duration (ms)": str(int(float(dur_s) * 1000)) if dur_s else "",
                })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} strictly unseen Indie Pop tracks -> {out_csv}")
    print(f"Source playlists: {source_playlists}")
    for r in rows[:15]:
        print(f"  {r['Artist Name(s)']} - {r['Track Name']}")
    return {"count": len(rows), "source_playlists": source_playlists, "out_csv": str(out_csv)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch strictly unseen Indie Pop candidate tracks via YTMusic.")
    parser.add_argument("--max-tracks", type=int, default=50)
    parser.add_argument("--out", type=Path, default=DEFAULT_PLAYLISTS_DIR / "indie_pop_unseen.csv")
    args = parser.parse_args()
    fetch_unseen_indie_pop(args.out, max_tracks=args.max_tracks)


if __name__ == "__main__":
    main()
