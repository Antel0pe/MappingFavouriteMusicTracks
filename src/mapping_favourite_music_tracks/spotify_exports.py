"""Export chronological Spotify playlists and clean behavioral hard negatives from local data exports."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

from mapping_favourite_music_tracks.ingest import DEFAULT_DATA_DIR, DEFAULT_PLAYLISTS_DIR

DEFAULT_ACCOUNT_DIR = DEFAULT_DATA_DIR / "spotify_account_data"
DEFAULT_HISTORY_DIR = DEFAULT_DATA_DIR / "spotify_extended_history"
DEFAULT_META_PATH = DEFAULT_ACCOUNT_DIR / "playlist_metadata.json"

CORE_2024_2026_PLAYLISTS = ("polo", "kroop", "possible", "badum", "quartz", "playing", "else")
EXTENDED_2023_PLAYLISTS = ("beige", "forward", "sweet")
TARGET_PLAYLISTS = CORE_2024_2026_PLAYLISTS + EXTENDED_2023_PLAYLISTS

PLAYLIST_ERA = {
    "polo": "2025-2026",
    "kroop": "2025-2026",
    "possible": "2024",
    "badum": "2024",
    "quartz": "2024",
    "playing": "2024",
    "else": "2024",
    "beige": "2023",
    "forward": "2023",
    "sweet": "2023",
}

CSV_FIELDS = ["Track URI", "Track Name", "Artist Name(s)", "Album Name", "Release Date", "Duration (ms)"]


def normalize_primary_artist(artist_str: str) -> str:
    """Normalize an artist string to its primary artist for strict artist-disjoint splits."""
    s = (artist_str or "").strip().lower()
    # Strip trailing parentheticals like (feat. ...)
    s = re.sub(r"\s*[\(\[](?:feat\.?|ft\.?|with ).*?[\)\]]", "", s)
    s = re.split(r"\s+(?:feat\.?|ft\.?|featuring)\s+", s)[0]
    for sep in (";", ",", " & ", " x "):
        if sep in s:
            s = s.split(sep)[0]
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def all_credited_artists(artist_str: str) -> set[str]:
    """Return normalized set of all credited artists (for checking overlap on unseen tracks)."""
    s = (artist_str or "").strip().lower()
    # Pull feat. artists into separator form
    s = re.sub(r"[\(\[](?:feat\.?|ft\.?|with )\s*([^\)\]]+)[\)\]]", r"; \1", s)
    s = re.sub(r"\s+(?:feat\.?|ft\.?|featuring)\s+", "; ", s)
    parts = re.split(r"[;,]|(?:\s+&\s+)", s)
    out = set()
    for p in parts:
        clean = re.sub(r"[^a-z0-9\s]+", " ", p)
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean:
            out.add(clean)
    return out


def _uri_to_id(uri: str) -> str:
    if not uri:
        return ""
    return uri.split("spotify:track:")[-1].strip()


def export_playlists_and_metadata(
    account_dir: Path = DEFAULT_ACCOUNT_DIR,
    playlists_dir: Path = DEFAULT_PLAYLISTS_DIR,
    meta_path: Path = DEFAULT_META_PATH,
    *,
    export_csvs: bool = True,
    playlists: tuple[str, ...] = TARGET_PLAYLISTS,
) -> dict[str, object]:
    pl_file = account_dir / "Playlist1.json"
    data = json.loads(pl_file.read_text(encoding="utf-8"))

    # Collect ALL saved URIs and ALL polo artists across entire Playlist1 + YourLibrary
    all_saved_uris: set[str] = set()
    all_saved_artists: set[str] = set()
    polo_artists: set[str] = set()
    for pl in data.get("playlists", []):
        pl_name = str(pl.get("name") or "")
        for it in pl.get("items", []):
            tr = it.get("track") or {}
            uri = str(tr.get("trackUri") or "")
            artist = str(tr.get("artistName") or "")
            if uri:
                all_saved_uris.add(uri)
            if artist:
                all_saved_artists |= all_credited_artists(artist)
                if pl_name == "polo":
                    polo_artists |= all_credited_artists(artist)

    lib_file = account_dir / "YourLibrary.json"
    if lib_file.exists():
        lib = json.loads(lib_file.read_text(encoding="utf-8"))
        for tr in lib.get("tracks", []):
            uri = str(tr.get("uri") or "")
            artist = str(tr.get("artist") or "")
            if uri:
                all_saved_uris.add(uri)
            if artist:
                all_saved_artists |= all_credited_artists(artist)

    track_meta: dict[str, dict[str, object]] = {}
    playlist_counts: dict[str, int] = {}
    playlists_dir.mkdir(parents=True, exist_ok=True)

    for pl in data.get("playlists", []):
        pl_name = str(pl.get("name") or "")
        if pl_name not in playlists:
            continue
        rows: list[dict[str, str]] = []
        seen_in_pl: set[str] = set()
        for it in pl.get("items", []):
            tr = it.get("track") or {}
            uri = str(tr.get("trackUri") or "").strip()
            tid = _uri_to_id(uri)
            name = str(tr.get("trackName") or "").strip()
            artist = str(tr.get("artistName") or "").strip()
            album = str(tr.get("albumName") or "").strip()
            added = str(it.get("addedDate") or "").strip()
            if not tid or not name:
                continue
            if tid not in seen_in_pl:
                seen_in_pl.add(tid)
                rows.append({
                    "Track URI": uri,
                    "Track Name": name,
                    "Artist Name(s)": artist,
                    "Album Name": album,
                    "Release Date": "",
                    "Duration (ms)": "",
                })
            rec = track_meta.setdefault(tid, {
                "spotify_id": tid,
                "spotify_uri": uri,
                "track_name": name,
                "artist_names": artist,
                "album_name": album,
                "playlists": [],
                "era": PLAYLIST_ERA.get(pl_name, "other"),
                "added_dates": [],
            })
            if pl_name not in rec["playlists"]:
                rec["playlists"].append(pl_name)
            if added:
                rec["added_dates"].append(added)

        playlist_counts[pl_name] = len(rows)
        # Do not overwrite existing polo.csv
        if export_csvs and pl_name != "polo":
            out_csv = playlists_dir / f"{pl_name}.csv"
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                w.writerows(rows)

    for rec in track_meta.values():
        dates = sorted(rec["added_dates"])
        rec["earliest_added_date"] = dates[0] if dates else ""
        rec["latest_added_date"] = dates[-1] if dates else ""
        # Assign most recent playlist era
        eras = {PLAYLIST_ERA.get(p, "other") for p in rec["playlists"]}
        for preferred in ("2025-2026", "2024", "2023", "other"):
            if preferred in eras:
                rec["era"] = preferred
                break

    summary = {
        "target_playlists": list(playlists),
        "playlist_counts": playlist_counts,
        "unique_target_tracks": len(track_meta),
        "tracks": track_meta,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "playlist_counts": playlist_counts,
        "unique_target_tracks": len(track_meta),
        "all_saved_uris": all_saved_uris,
        "all_saved_artists": all_saved_artists,
        "polo_artists": polo_artists,
    }


def export_history_skipped_negatives(
    history_dir: Path = DEFAULT_HISTORY_DIR,
    playlists_dir: Path = DEFAULT_PLAYLISTS_DIR,
    *,
    all_saved_uris: set[str],
    polo_artists: set[str],
    max_tracks: int = 50,
    min_ms: int = 10_000,
    max_ms: int = 90_000,
    out_name: str = "history_skipped_2024_2026.csv",
) -> dict[str, object]:
    files = sorted(glob.glob(str(history_dir / "Streaming_History_Audio_202[456]*.json")))
    stats: dict[str, dict[str, object]] = defaultdict(lambda: {
        "uri": "",
        "name": "",
        "artist": "",
        "album": "",
        "plays": 0,
        "completed": 0,
        "fwd_or_skipped": 0,
        "max_ms": 0,
        "latest_ts": "",
        "reasons_start": set(),
    })

    for fp in files:
        events = json.loads(Path(fp).read_text(encoding="utf-8"))
        for e in events:
            uri = e.get("spotify_track_uri")
            if not uri:
                continue
            d = stats[uri]
            d["uri"] = uri
            d["plays"] += 1
            ms = int(e.get("ms_played") or 0)
            d["max_ms"] = max(d["max_ms"], ms)
            if e.get("reason_end") == "trackdone":
                d["completed"] += 1
            if e.get("skipped") is True or e.get("reason_end") == "fwdbtn":
                d["fwd_or_skipped"] += 1
            ts = str(e.get("ts") or "")
            if ts > d["latest_ts"]:
                d["latest_ts"] = ts
            if e.get("reason_start"):
                d["reasons_start"].add(str(e.get("reason_start")))
            if not d["name"]:
                d["name"] = str(e.get("master_metadata_track_name") or "").strip()
                d["artist"] = str(e.get("master_metadata_album_artist_name") or "").strip()
                d["album"] = str(e.get("master_metadata_album_name") or "").strip()

    candidates: list[dict[str, object]] = []
    for uri, d in stats.items():
        if uri in all_saved_uris:
            continue
        if not d["name"] or not d["artist"]:
            continue
        if not (1 <= d["plays"] <= 2):
            continue
        if d["completed"] != 0:
            continue
        if d["fwd_or_skipped"] < 1:
            continue
        if not (min_ms <= d["max_ms"] <= max_ms):
            continue
        if all_credited_artists(d["artist"]) & polo_artists:
            continue
        candidates.append(d)

    # Sort most recent first, deduplicate by primary artist so we get diverse artists
    candidates.sort(key=lambda x: x["latest_ts"], reverse=True)
    selected: list[dict[str, object]] = []
    seen_artists: set[str] = set()
    for c in candidates:
        pa = normalize_primary_artist(str(c["artist"]))
        if not pa or pa in seen_artists:
            continue
        seen_artists.add(pa)
        selected.append(c)
        if len(selected) >= max_tracks:
            break

    out_csv = playlists_dir / out_name
    exported = False
    if len(candidates) >= 30:
        rows = [
            {
                "Track URI": str(c["uri"]),
                "Track Name": str(c["name"]),
                "Artist Name(s)": str(c["artist"]),
                "Album Name": str(c["album"]),
                "Release Date": "",
                "Duration (ms)": "",
            }
            for c in selected
        ]
        playlists_dir.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        exported = True

    return {
        "history_files": len(files),
        "total_candidates": len(candidates),
        "selected_diverse_artist_count": len(selected),
        "exported": exported,
        "out_csv": str(out_csv) if exported else None,
        "samples": [
            {
                "artist": c["artist"],
                "name": c["name"],
                "plays": c["plays"],
                "max_ms": c["max_ms"],
                "latest_ts": c["latest_ts"],
            }
            for c in selected[:15]
        ],
    }


def export_history_passive_negatives(
    history_dir: Path = DEFAULT_HISTORY_DIR,
    playlists_dir: Path = DEFAULT_PLAYLISTS_DIR,
    *,
    all_saved_uris: set[str],
    polo_artists: set[str],
    exclude_ids: set[str] | None = None,
    max_tracks: int = 50,
    min_date: str = "2025-07-01",
    out_name: str = "history_passive_2025_2026.csv",
) -> dict[str, object]:
    """Export in-distribution Spotify autoplay tracks heard once in 2025-07..2026-12 and never saved or replayed."""
    files = sorted(glob.glob(str(history_dir / "Streaming_History_Audio_202[456]*.json")))
    stats: dict[str, dict[str, object]] = defaultdict(lambda: {
        "uri": "",
        "id": "",
        "name": "",
        "artist": "",
        "album": "",
        "plays": 0,
        "completed": 0,
        "auto_start": 0,
        "latest_ts": "",
    })

    for fp in files:
        events = json.loads(Path(fp).read_text(encoding="utf-8"))
        for e in events:
            uri = e.get("spotify_track_uri")
            if not uri:
                continue
            d = stats[uri]
            d["uri"] = uri
            d["id"] = _uri_to_id(uri)
            d["plays"] += 1
            if e.get("reason_end") == "trackdone":
                d["completed"] += 1
            if e.get("reason_start") == "trackdone":
                d["auto_start"] += 1
            ts = str(e.get("ts") or "")
            if ts > d["latest_ts"]:
                d["latest_ts"] = ts
            if not d["name"]:
                d["name"] = str(e.get("master_metadata_track_name") or "").strip()
                d["artist"] = str(e.get("master_metadata_album_artist_name") or "").strip()
                d["album"] = str(e.get("master_metadata_album_name") or "").strip()

    noise_re = re.compile(r"\b(?:instrumental|karaoke|sped up|slowed|nightcore|lo-?fi|phonk|acoustic|remix|live)\b", re.I)
    excl = exclude_ids or set()
    candidates: list[dict[str, object]] = []
    for uri, d in stats.items():
        if uri in all_saved_uris or d["id"] in excl:
            continue
        if not d["name"] or not d["artist"]:
            continue
        if noise_re.search(str(d["name"])):
            continue
        if d["plays"] != 1 or d["completed"] != 1 or d["auto_start"] != 1:
            continue
        if d["latest_ts"] < min_date:
            continue
        if all_credited_artists(str(d["artist"])) & polo_artists:
            continue
        candidates.append(d)

    # Spread evenly across 2025-07..2026-12 (not just one single listening session/day!)
    # and require unique primary artist + at most 1 track per calendar date
    candidates.sort(key=lambda x: x["latest_ts"], reverse=True)
    selected: list[dict[str, object]] = []
    seen_artists: set[str] = set()
    seen_dates: set[str] = set()
    # First pass: 1 per day across dates to maximize diversity of listening sessions
    for c in candidates:
        pa = normalize_primary_artist(str(c["artist"]))
        dt = str(c["latest_ts"])[:10]
        if not pa or pa in seen_artists or dt in seen_dates:
            continue
        seen_artists.add(pa)
        seen_dates.add(dt)
        selected.append(c)
        if len(selected) >= max_tracks:
            break
    # Second pass if fewer than max_tracks unique dates
    if len(selected) < max_tracks:
        for c in candidates:
            pa = normalize_primary_artist(str(c["artist"]))
            if not pa or pa in seen_artists:
                continue
            seen_artists.add(pa)
            selected.append(c)
            if len(selected) >= max_tracks:
                break

    out_csv = playlists_dir / out_name
    rows = [
        {
            "Track URI": str(c["uri"]),
            "Track Name": str(c["name"]),
            "Artist Name(s)": str(c["artist"]),
            "Album Name": str(c["album"]),
            "Release Date": "",
            "Duration (ms)": "",
        }
        for c in selected
    ]
    playlists_dir.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    return {
        "history_files": len(files),
        "total_candidates": len(candidates),
        "selected_count": len(selected),
        "unique_dates": len({str(c["latest_ts"])[:10] for c in selected}),
        "out_csv": str(out_csv),
        "samples": [
            {
                "artist": c["artist"],
                "name": c["name"],
                "latest_ts": c["latest_ts"],
            }
            for c in selected[:20]
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export recent Spotify playlists and passive history negatives.")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--max-negatives", type=int, default=45)
    args = parser.parse_args(argv)

    res = export_playlists_and_metadata(export_csvs=not args.no_csv)
    print("Playlist counts (2023-2026):", res["playlist_counts"])
    print("Unique target tracks:", res["unique_target_tracks"])
    print("Total saved URIs across all playlists + library:", len(res["all_saved_uris"]))
    print("Polo artists:", len(res["polo_artists"]))

    manifest_path = DEFAULT_DATA_DIR / "manifest.csv"
    exclude_ids: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("spotify_id"):
                    exclude_ids.add(row["spotify_id"])

    neg = export_history_passive_negatives(
        all_saved_uris=res["all_saved_uris"],
        polo_artists=res["polo_artists"],
        exclude_ids=exclude_ids,
        max_tracks=args.max_negatives,
    )
    print(f"\nHistory passive autoplay negatives (2025-07+, {neg['history_files']} files):")
    print(f"  Total candidates: {neg['total_candidates']}")
    print(f"  Selected (diverse artists & dates): {neg['selected_count']} across {neg['unique_dates']} dates")
    print(f"  Exported -> {neg['out_csv']}")
    for s in neg["samples"]:
        print(f"    {s['latest_ts'][:10]} | {s['artist']} - {s['name']}")


if __name__ == "__main__":
    main()
