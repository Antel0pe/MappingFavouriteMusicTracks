"""Ingest Exportify Spotify playlist CSVs, match tracks on YouTube Music, and download audio locally."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from rapidfuzz import fuzz
from yt_dlp import YoutubeDL
from ytmusicapi import YTMusic

DEFAULT_DATA_DIR = Path("data")
DEFAULT_PLAYLISTS_DIR = DEFAULT_DATA_DIR / "playlists"
DEFAULT_AUDIO_DIR = DEFAULT_DATA_DIR / "audio"
DEFAULT_MANIFEST_PATH = DEFAULT_DATA_DIR / "manifest.csv"

MANIFEST_COLUMNS = [
    "spotify_id",
    "spotify_uri",
    "playlists",
    "track_name",
    "artist_names",
    "album_name",
    "release_date",
    "spotify_duration_s",
    "yt_video_id",
    "yt_title",
    "yt_artists",
    "yt_duration_s",
    "yt_result_type",
    "duration_diff_s",
    "match_score",
    "match_status",
    "audio_path",
    "download_status",
    "error",
]

VARIANT_KEYWORDS = (
    "live",
    "karaoke",
    "instrumental",
    "cover",
    "sped up",
    "slowed",
    "nightcore",
    "8d",
    "acoustic",
    "remix",
    "radio edit",
    "clean",
    "tribute",
    "parody",
)

_PAREN_NOISE_RE = re.compile(
    r"\s*[\(\[](?:feat\.?|ft\.?|with |remaster(?:ed)?|deluxe|bonus|explicit|clean|album version|single version|mono|stereo|from )[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_DASH_REMASTER_RE = re.compile(
    r"\s+-\s+(?:\d{4}\s+)?(?:remaster(?:ed)?|single version|album version|radio edit|explicit|mono|stereo|bonus track).*$",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def _clean_title(title: str) -> str:
    cleaned = _PAREN_NOISE_RE.sub("", title or "")
    cleaned = _DASH_REMASTER_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = _NON_ALNUM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_duration_to_seconds(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        # Exportify uses milliseconds; durations > 3600 are treated as ms.
        num = float(value)
        return round(num / 1000.0, 2) if num > 3600 else round(num, 2)
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            return round(nums[0] * 60 + nums[1], 2)
        if len(nums) == 3:
            return round(nums[0] * 3600 + nums[1] * 60 + nums[2], 2)
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return round(num / 1000.0, 2) if num > 3600 else round(num, 2)


def _find_column(columns: Iterable[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def _extract_spotify_id(uri_or_id: str, track_name: str, artist_names: str) -> str:
    raw = (uri_or_id or "").strip()
    if raw:
        if "spotify:track:" in raw:
            return raw.split("spotify:track:")[-1].strip()
        if "open.spotify.com/track/" in raw:
            return raw.split("open.spotify.com/track/")[-1].split("?")[0].strip()
        if re.fullmatch(r"[A-Za-z0-9]{22}", raw):
            return raw
    # Deterministic fallback ID if CSV lacks Spotify URIs
    digest = hashlib.sha1(f"{artist_names}::{track_name}".lower().encode("utf-8")).hexdigest()
    return f"local_{digest[:16]}"


def _split_artists(artist_names: str) -> list[str]:
    if not artist_names:
        return []
    # Exportify commonly joins multiple artists with ";" or ", "
    sep = ";" if ";" in artist_names else ","
    return [part.strip() for part in artist_names.split(sep) if part.strip()]


def load_exportify_csvs(playlists_dir: Path, csv_paths: list[Path] | None = None) -> pd.DataFrame:
    """Load and deduplicate one or more Exportify CSV exports."""
    files = list(csv_paths) if csv_paths else sorted(playlists_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No playlist CSV files found in {playlists_dir}. "
            "Export playlists from Exportify into this folder first."
        )

    records: dict[str, dict[str, object]] = {}
    for csv_path in files:
        playlist_name = csv_path.stem
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if df.empty:
            continue

        col_uri = _find_column(df.columns, ("Track URI", "Spotify URI", "Track ID", "Spotify ID", "URI"))
        col_track = _find_column(df.columns, ("Track Name", "Track", "Title", "Song"))
        col_artist = _find_column(df.columns, ("Artist Name(s)", "Artist Name", "Artists", "Artist"))
        col_album = _find_column(df.columns, ("Album Name", "Album"))
        col_duration = _find_column(df.columns, ("Duration (ms)", "Track Duration (ms)", "Duration"))
        col_release = _find_column(df.columns, ("Release Date", "Album Release Date"))

        if not col_track or not col_artist:
            raise ValueError(
                f"CSV {csv_path} is missing required Track/Artist columns. "
                f"Found columns: {list(df.columns)}"
            )

        for _, row in df.iterrows():
            track_name = str(row[col_track]).strip()
            artist_names = str(row[col_artist]).strip()
            if not track_name:
                continue

            raw_uri = str(row[col_uri]).strip() if col_uri else ""
            spotify_id = _extract_spotify_id(raw_uri, track_name, artist_names)
            spotify_uri = raw_uri or (
                f"spotify:track:{spotify_id}" if not spotify_id.startswith("local_") else ""
            )

            if spotify_id in records:
                existing_playlists = set(str(records[spotify_id]["playlists"]).split("|"))
                existing_playlists.add(playlist_name)
                records[spotify_id]["playlists"] = "|".join(sorted(p for p in existing_playlists if p))
                continue

            duration_s = _parse_duration_to_seconds(row[col_duration]) if col_duration else None
            records[spotify_id] = {
                "spotify_id": spotify_id,
                "spotify_uri": spotify_uri,
                "playlists": playlist_name,
                "track_name": track_name,
                "artist_names": artist_names,
                "album_name": str(row[col_album]).strip() if col_album else "",
                "release_date": str(row[col_release]).strip() if col_release else "",
                "spotify_duration_s": duration_s,
            }

    if not records:
        return pd.DataFrame(columns=MANIFEST_COLUMNS[:8])

    return pd.DataFrame(list(records.values()))


@dataclass
class MatchCandidate:
    video_id: str
    title: str
    artists: str
    duration_s: float | None
    result_type: str
    duration_diff_s: float | None
    score: float


def _score_candidate(
    candidate: dict,
    track_name: str,
    artist_names: str,
    album_name: str,
    spotify_duration_s: float | None,
) -> MatchCandidate | None:
    video_id = candidate.get("videoId")
    if not video_id:
        return None

    cand_title = str(candidate.get("title") or "").strip()
    cand_artist_list = [
        str(a.get("name", "")).strip()
        for a in (candidate.get("artists") or [])
        if isinstance(a, dict) and a.get("name")
    ]
    cand_artists = "; ".join(cand_artist_list)
    result_type = str(candidate.get("resultType") or "unknown").lower()

    cand_duration_s: float | None = None
    if candidate.get("duration_seconds") is not None:
        cand_duration_s = float(candidate["duration_seconds"])
    elif candidate.get("duration"):
        cand_duration_s = _parse_duration_to_seconds(candidate["duration"])

    target_title_norm = _normalize_text(_clean_title(track_name))
    cand_title_norm = _normalize_text(_clean_title(cand_title))
    title_sim = max(
        fuzz.ratio(target_title_norm, cand_title_norm),
        fuzz.token_sort_ratio(target_title_norm, cand_title_norm),
    ) / 100.0

    target_artists = _split_artists(artist_names)
    primary_artist_norm = _normalize_text(target_artists[0]) if target_artists else ""
    all_target_artists_norm = _normalize_text(" ".join(target_artists))
    cand_artists_norm = _normalize_text(" ".join(cand_artist_list))

    if cand_artists_norm and primary_artist_norm:
        artist_sim = max(
            fuzz.token_set_ratio(primary_artist_norm, cand_artists_norm),
            fuzz.token_sort_ratio(all_target_artists_norm, cand_artists_norm),
        ) / 100.0
    elif primary_artist_norm:
        # Some video results omit structured artists and put artist in title
        artist_sim = fuzz.partial_ratio(primary_artist_norm, _normalize_text(cand_title)) / 100.0
    else:
        artist_sim = 0.5

    duration_diff_s: float | None = None
    if spotify_duration_s is not None and cand_duration_s is not None:
        duration_diff_s = round(abs(cand_duration_s - spotify_duration_s), 2)
        if duration_diff_s <= 3.0:
            dur_score = 1.0
        elif duration_diff_s <= 6.0:
            dur_score = 0.85
        elif duration_diff_s <= 12.0:
            dur_score = 0.50
        elif duration_diff_s <= 25.0:
            dur_score = 0.20
        else:
            dur_score = 0.0
        score = 0.45 * title_sim + 0.30 * artist_sim + 0.25 * dur_score
    else:
        score = 0.60 * title_sim + 0.40 * artist_sim

    # Penalize unwanted variants (live/remix/karaoke/etc.) unless requested in Spotify metadata
    source_context = f"{track_name} {album_name}".lower()
    cand_lower = cand_title.lower()
    for kw in VARIANT_KEYWORDS:
        if kw in cand_lower and kw not in source_context:
            score -= 0.25
            break

    if result_type == "song":
        score += 0.05

    score = round(max(0.0, min(1.0, score)), 3)
    return MatchCandidate(
        video_id=video_id,
        title=cand_title,
        artists=cand_artists,
        duration_s=cand_duration_s,
        result_type=result_type,
        duration_diff_s=duration_diff_s,
        score=score,
    )


def match_track_on_ytmusic(
    yt: YTMusic,
    track_name: str,
    artist_names: str,
    album_name: str = "",
    spotify_duration_s: float | None = None,
) -> MatchCandidate | None:
    """Search YouTube Music (songs first, then videos fallback) and return the best match."""
    artists = _split_artists(artist_names)
    primary_artist = artists[0] if artists else ""
    cleaned_title = _clean_title(track_name)
    query = f"{primary_artist} {cleaned_title}".strip()

    candidates: list[MatchCandidate] = []
    for search_filter, limit in (("songs", 8), ("videos", 5)):
        results = yt.search(query, filter=search_filter, limit=limit) or []
        for item in results:
            scored = _score_candidate(
                item,
                track_name=track_name,
                artist_names=artist_names,
                album_name=album_name,
                spotify_duration_s=spotify_duration_s,
            )
            if scored is not None:
                candidates.append(scored)

        if candidates and max(c.score for c in candidates) >= 0.78:
            break

    if not candidates:
        return None

    return max(candidates, key=lambda c: (c.score, c.result_type == "song"))


def _load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MANIFEST_COLUMNS]


def _save_manifest(df: pd.DataFrame, manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".csv.tmp")
    df[MANIFEST_COLUMNS].to_csv(tmp_path, index=False)
    tmp_path.replace(manifest_path)


def match_playlists(
    playlists_dir: Path = DEFAULT_PLAYLISTS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    csv_paths: list[Path] | None = None,
    rematch: bool = False,
    sleep_seconds: float = 0.25,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load Exportify CSVs, match unmatched tracks on YouTube Music, and save manifest."""
    tracks_df = load_exportify_csvs(playlists_dir=playlists_dir, csv_paths=csv_paths)
    existing_df = _load_manifest(manifest_path)
    existing_by_id = {
        row["spotify_id"]: dict(row)
        for _, row in existing_df.iterrows()
        if row["spotify_id"]
    }

    yt = YTMusic()
    rows: list[dict[str, object]] = []
    matched_now = 0

    for _, track in tracks_df.iterrows():
        spotify_id = str(track["spotify_id"])
        prev = existing_by_id.get(spotify_id)

        row: dict[str, object] = {col: "" for col in MANIFEST_COLUMNS}
        if prev:
            row.update(prev)

        # Always refresh Spotify metadata & playlist membership
        row["spotify_id"] = spotify_id
        row["spotify_uri"] = track["spotify_uri"]
        row["playlists"] = track["playlists"]
        row["track_name"] = track["track_name"]
        row["artist_names"] = track["artist_names"]
        row["album_name"] = track["album_name"]
        row["release_date"] = track["release_date"]
        row["spotify_duration_s"] = (
            "" if pd.isna(track["spotify_duration_s"]) else track["spotify_duration_s"]
        )

        needs_match = rematch or not str(row.get("yt_video_id") or "").strip()
        if needs_match and (limit is None or matched_now < limit):
            matched_now += 1
            dur_s = None if pd.isna(track["spotify_duration_s"]) else float(track["spotify_duration_s"])
            try:
                best = match_track_on_ytmusic(
                    yt=yt,
                    track_name=str(track["track_name"]),
                    artist_names=str(track["artist_names"]),
                    album_name=str(track["album_name"]),
                    spotify_duration_s=dur_s,
                )
            except Exception as exc:
                row["match_status"] = "error"
                row["error"] = f"match failed: {exc}"
                best = None

            if best is not None:
                is_high = best.score >= 0.80 and (
                    best.duration_diff_s is None or best.duration_diff_s <= 6.0
                )
                row["yt_video_id"] = best.video_id
                row["yt_title"] = best.title
                row["yt_artists"] = best.artists
                row["yt_duration_s"] = "" if best.duration_s is None else best.duration_s
                row["yt_result_type"] = best.result_type
                row["duration_diff_s"] = "" if best.duration_diff_s is None else best.duration_diff_s
                row["match_score"] = best.score
                row["match_status"] = "high" if is_high else "review"
                row["error"] = ""
                print(
                    f"[{row['match_status']:6s}] {track['artist_names']} - {track['track_name']} "
                    f"-> {best.video_id} ({best.title}, score={best.score:.2f}, diff={best.duration_diff_s}s)"
                )
            elif not row["error"]:
                row["match_status"] = "missing"
                print(f"[missing] {track['artist_names']} - {track['track_name']}")

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        rows.append(row)

    # Preserve any previously tracked rows not in the current CSV batch
    current_ids = {str(r["spotify_id"]) for r in rows}
    for sid, prev in existing_by_id.items():
        if sid not in current_ids:
            rows.append(prev)

    manifest_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    _save_manifest(manifest_df, manifest_path)
    return manifest_df


def download_tracks(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    audio_format: str = "opus",
    only_high: bool = False,
    sleep_seconds: float = 1.5,
    cookies_from_browser: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Download matched tracks listed in manifest.csv into audio_dir via yt-dlp."""
    manifest_df = _load_manifest(manifest_path)
    if manifest_df.empty:
        raise FileNotFoundError(
            f"Manifest {manifest_path} is empty or missing. Run `ingest-tracks match` first."
        )

    audio_dir.mkdir(parents=True, exist_ok=True)
    downloaded_now = 0

    for idx, row in manifest_df.iterrows():
        video_id = str(row["yt_video_id"]).strip()
        if not video_id:
            continue

        if only_high and str(row["match_status"]).strip() != "high":
            continue

        spotify_id = str(row["spotify_id"]).strip()
        target_path = audio_dir / f"{spotify_id}.{audio_format}"

        if target_path.exists() and target_path.stat().st_size > 0:
            manifest_df.at[idx, "audio_path"] = str(target_path)
            manifest_df.at[idx, "download_status"] = "downloaded"
            manifest_df.at[idx, "error"] = ""
            continue

        if limit is not None and downloaded_now >= limit:
            continue

        url = f"https://music.youtube.com/watch?v={video_id}"
        ydl_opts: dict[str, object] = {
            "format": "bestaudio/best",
            "outtmpl": str(audio_dir / f"{spotify_id}.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": audio_format,
                    "preferredquality": "0",
                }
            ],
        }
        if cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

        try:
            with YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            if target_path.exists() and target_path.stat().st_size > 0:
                manifest_df.at[idx, "audio_path"] = str(target_path)
                manifest_df.at[idx, "download_status"] = "downloaded"
                manifest_df.at[idx, "error"] = ""
                print(f"[saved] {row['artist_names']} - {row['track_name']} -> {target_path}")
            else:
                manifest_df.at[idx, "download_status"] = "error"
                manifest_df.at[idx, "error"] = f"expected output file missing: {target_path}"
                print(f"[error] {row['artist_names']} - {row['track_name']}: output file missing")
        except Exception as exc:
            manifest_df.at[idx, "download_status"] = "error"
            manifest_df.at[idx, "error"] = f"download failed: {exc}"
            print(f"[error] {row['artist_names']} - {row['track_name']}: {exc}")

        downloaded_now += 1
        _save_manifest(manifest_df, manifest_path)

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    _save_manifest(manifest_df, manifest_path)
    return manifest_df


def print_status(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> None:
    """Print a summary of match and download status from manifest.csv."""
    df = _load_manifest(manifest_path)
    if df.empty:
        print(f"No tracks found in {manifest_path}.")
        return

    total = len(df)
    high = int((df["match_status"] == "high").sum())
    review = int((df["match_status"] == "review").sum())
    missing = int((df["match_status"] == "missing").sum())
    downloaded = int((df["download_status"] == "downloaded").sum())
    errors = int((df["error"] != "").sum())

    print(f"Manifest: {manifest_path}")
    print(f"  Total tracks : {total}")
    print(f"  Match high   : {high}")
    print(f"  Match review : {review}")
    print(f"  Match missing: {missing}")
    print(f"  Downloaded   : {downloaded}")
    print(f"  Errors       : {errors}")

    needs_attention = df[(df["match_status"] == "review") | (df["match_status"] == "missing") | (df["error"] != "")]
    if not needs_attention.empty:
        print("\nTracks needing review:")
        cols = ["spotify_id", "artist_names", "track_name", "yt_title", "duration_diff_s", "match_score", "match_status", "error"]
        print(needs_attention[cols].to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ingest-tracks",
        description="Match Exportify Spotify playlist CSVs on YouTube Music and download local audio.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_match_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--playlists-dir", type=Path, default=DEFAULT_PLAYLISTS_DIR, help="Directory with Exportify CSVs.")
        p.add_argument("--csv", type=Path, action="append", dest="csv_paths", help="Specific Exportify CSV file(s) to load.")
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Manifest CSV path.")
        p.add_argument("--rematch", action="store_true", help="Re-query YouTube Music even for already matched tracks.")
        p.add_argument("--match-sleep", type=float, default=0.25, help="Delay (s) between YouTube Music searches.")
        p.add_argument("--limit", type=int, default=None, help="Max tracks to process in this run.")

    def add_download_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR, help="Local directory for downloaded audio.")
        p.add_argument("--format", dest="audio_format", default="opus", choices=("opus", "m4a", "wav", "mp3"), help="Output audio codec.")
        p.add_argument("--only-high", action="store_true", help="Only download tracks with match_status=high.")
        p.add_argument("--sleep", type=float, default=1.5, help="Delay (s) between yt-dlp downloads.")
        p.add_argument("--cookies-from-browser", default=None, help="Optional browser name for yt-dlp cookies (e.g. chrome, firefox).")

    p_match = sub.add_parser("match", help="Read Exportify CSVs and match tracks on YouTube Music.")
    add_match_args(p_match)

    p_download = sub.add_parser("download", help="Download audio for matched tracks in manifest.csv.")
    p_download.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Manifest CSV path.")
    p_download.add_argument("--limit", type=int, default=None, help="Max tracks to download in this run.")
    add_download_args(p_download)

    p_sync = sub.add_parser("sync", help="Run match followed by download.")
    add_match_args(p_sync)
    add_download_args(p_sync)

    p_status = sub.add_parser("status", help="Show match and download summary from manifest.csv.")
    p_status.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Manifest CSV path.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "match":
        match_playlists(
            playlists_dir=args.playlists_dir,
            manifest_path=args.manifest,
            csv_paths=args.csv_paths,
            rematch=args.rematch,
            sleep_seconds=args.match_sleep,
            limit=args.limit,
        )
        print_status(args.manifest)
    elif args.command == "download":
        download_tracks(
            manifest_path=args.manifest,
            audio_dir=args.audio_dir,
            audio_format=args.audio_format,
            only_high=args.only_high,
            sleep_seconds=args.sleep,
            cookies_from_browser=args.cookies_from_browser,
            limit=args.limit,
        )
        print_status(args.manifest)
    elif args.command == "sync":
        match_playlists(
            playlists_dir=args.playlists_dir,
            manifest_path=args.manifest,
            csv_paths=args.csv_paths,
            rematch=args.rematch,
            sleep_seconds=args.match_sleep,
            limit=args.limit,
        )
        download_tracks(
            manifest_path=args.manifest,
            audio_dir=args.audio_dir,
            audio_format=args.audio_format,
            only_high=args.only_high,
            sleep_seconds=args.sleep,
            cookies_from_browser=args.cookies_from_browser,
            limit=args.limit,
        )
        print_status(args.manifest)
    elif args.command == "status":
        print_status(args.manifest)


if __name__ == "__main__":
    main()
