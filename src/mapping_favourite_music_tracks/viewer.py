"""Local web audio player and moment/section annotator for downloaded music tracks."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

from mapping_favourite_music_tracks.audio_analysis import (
    ALL_STEM_SOURCES,
    CHORD_FLOW_METHOD,
    DEFAULT_FEATURES_DIR,
    DEFAULT_STEMS_DIR,
    DRUM_PATTERN_METHOD,
    FELT_BEATS_DRUM_METHOD,
    SECTION_METRICS_METHOD,
    VOCAL_CONTOUR_METHOD,
    ensure_alt_tab_predictions,
    ensure_chord_flow,
    ensure_drum_patterns,
    ensure_felt_beats,
    ensure_instrumental_pitch,
    ensure_section_metrics,
    ensure_vocal_contour,
    ensure_vocal_energy,
    extract_beats_for_track,
    get_available_stems,
    get_stem_paths,
    get_track_bpm,
    has_extracted_beats,
    has_extracted_stems,
    has_full_stems,
    load_track_features,
    separate_and_analyze_track,
)
from mapping_favourite_music_tracks.ingest import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_PATH,
)
from mapping_favourite_music_tracks.predictions import (
    DEFAULT_PREDICTIONS_PATH,
    get_track_prediction,
    load_predictions_raw,
    set_track_prediction,
    set_track_predictions,
)
from mapping_favourite_music_tracks.wave_lab import (
    DEFAULT_NUM_POINTS,
    inspect_section,
    render_section_wav,
)

DEFAULT_ANNOTATIONS_PATH = DEFAULT_DATA_DIR / "annotations.json"
STATIC_DIR = Path(__file__).parent / "static"

AUDIO_EXTENSIONS = {".opus", ".m4a", ".mp3", ".wav", ".ogg", ".flac", ".webm"}
MIME_OVERRIDES = {
    ".opus": "audio/ogg",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FEATURE_SUMMARY_LOCK = threading.Lock()
_FEATURE_SUMMARY_CACHE: dict[Path, tuple[int, int, dict[str, object]]] = {}
VALID_TIERS = ("S", "A", "B", "C", "D", "F")
TIER_RANK = {"S": 5, "A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
TIER_DESCRIPTIONS = {
    "S": "Tell friends — loop multiple times, remember the name, share it",
    "A": "Loop — really great, loop it and glance at the name to replay",
    "B": "Add to playlist — good song, would add to playlist",
    "C": "Maybe add — caught my ear, 50/50 on adding to playlist",
    "D": "Interesting, pass — interesting song, but not adding to playlist",
    "F": "Skip",
}


def load_annotations_raw(annotations_path: Path = DEFAULT_ANNOTATIONS_PATH) -> dict:
    """Load the raw annotations JSON dict from disk."""
    if not annotations_path.exists():
        return {"version": 1, "tracks": {}}
    try:
        data = json.loads(annotations_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "tracks": {}}
    if not isinstance(data, dict):
        return {"version": 1, "tracks": {}}
    data.setdefault("version", 1)
    data.setdefault("tracks", {})
    return data


def save_annotations_raw(data: dict, annotations_path: Path = DEFAULT_ANNOTATIONS_PATH) -> None:
    """Atomically write annotations JSON to disk."""
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = annotations_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(annotations_path)


def load_annotations(annotations_path: Path = DEFAULT_ANNOTATIONS_PATH) -> pd.DataFrame:
    """Load all saved moment & section annotations as a tidy pandas DataFrame for notebooks."""
    raw = load_annotations_raw(annotations_path)
    rows: list[dict[str, object]] = []
    for track_id, track_entry in (raw.get("tracks") or {}).items():
        if not isinstance(track_entry, dict):
            continue
        track_name = track_entry.get("track_name", "")
        artist_names = track_entry.get("artist_names", "")
        playlists = track_entry.get("playlists", "")
        for item in track_entry.get("items") or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type", "")
            start = item.get("time") if item_type == "moment" else item.get("start")
            end = item.get("time") if item_type == "moment" else item.get("end")
            duration = (
                0.0
                if item_type == "moment"
                else (round(float(end) - float(start), 3) if start is not None and end is not None else None)
            )
            tier = track_entry.get("tier")
            rows.append(
                {
                    "track_id": track_id,
                    "track_name": track_name,
                    "artist_names": artist_names,
                    "playlists": playlists,
                    "track_tier": tier,
                    "track_tier_rank": TIER_RANK.get(tier) if tier else None,
                    "annotation_id": item.get("id", ""),
                    "type": item_type,
                    "start_s": start,
                    "end_s": end,
                    "duration_s": duration,
                    "note": item.get("note", ""),
                    "created_at": item.get("created_at", ""),
                }
            )
    cols = [
        "track_id",
        "track_name",
        "artist_names",
        "playlists",
        "track_tier",
        "track_tier_rank",
        "annotation_id",
        "type",
        "start_s",
        "end_s",
        "duration_s",
        "note",
        "created_at",
    ]
    return pd.DataFrame(rows, columns=cols)


def load_track_tiers(
    annotations_path: Path = DEFAULT_ANNOTATIONS_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> pd.DataFrame:
    """Load per-track S/A/B/C/D/F tiers, predicted tiers, and annotation counts as a pandas DataFrame."""
    raw = load_annotations_raw(annotations_path)
    pred_tracks = load_predictions_raw(predictions_path).get("tracks") or {}
    rows: list[dict[str, object]] = []
    for track_id, entry in (raw.get("tracks") or {}).items():
        if not isinstance(entry, dict):
            continue
        items = entry.get("items") or []
        tier = entry.get("tier")
        pred_entry = pred_tracks.get(track_id) if isinstance(pred_tracks, dict) else None
        predicted_tier = pred_entry.get("predicted_tier") if isinstance(pred_entry, dict) else None
        rows.append(
            {
                "track_id": track_id,
                "track_name": entry.get("track_name", ""),
                "artist_names": entry.get("artist_names", ""),
                "playlists": entry.get("playlists", ""),
                "tier": tier,
                "tier_rank": TIER_RANK.get(tier) if tier else None,
                "predicted_tier": predicted_tier,
                "predicted_tier_rank": TIER_RANK.get(str(predicted_tier)) if predicted_tier else None,
                "track_note": entry.get("track_note", ""),
                "moment_count": sum(1 for i in items if isinstance(i, dict) and i.get("type") == "moment"),
                "section_count": sum(1 for i in items if isinstance(i, dict) and i.get("type") == "section"),
            }
        )
    cols = [
        "track_id",
        "track_name",
        "artist_names",
        "playlists",
        "tier",
        "tier_rank",
        "predicted_tier",
        "predicted_tier_rank",
        "track_note",
        "moment_count",
        "section_count",
    ]
    return pd.DataFrame(rows, columns=cols)


load_track_scores = load_track_tiers


def load_section_ratings(annotations_path: Path = DEFAULT_ANNOTATIONS_PATH) -> pd.DataFrame:
    """Load all saved 10-second section like ratings (0-3) as a tidy pandas DataFrame."""
    raw = load_annotations_raw(annotations_path)
    rows: list[dict[str, object]] = []
    for track_id, entry in (raw.get("tracks") or {}).items():
        if not isinstance(entry, dict):
            continue
        track_name = entry.get("track_name", "")
        artist_names = entry.get("artist_names", "")
        playlists = entry.get("playlists", "")
        tier = entry.get("tier")
        for pt in entry.get("section_ratings") or []:
            if not isinstance(pt, dict):
                continue
            start = pt.get("start")
            end = pt.get("end")
            rows.append(
                {
                    "track_id": track_id,
                    "track_name": track_name,
                    "artist_names": artist_names,
                    "playlists": playlists,
                    "track_tier": tier,
                    "track_tier_rank": TIER_RANK.get(tier) if tier else None,
                    "time_s": pt.get("time"),
                    "start_s": start,
                    "end_s": end,
                    "rating": pt.get("rating", 0),
                }
            )
    cols = [
        "track_id",
        "track_name",
        "artist_names",
        "playlists",
        "track_tier",
        "track_tier_rank",
        "time_s",
        "start_s",
        "end_s",
        "rating",
    ]
    return pd.DataFrame(rows, columns=cols)


def _get_feature_summary(track_id: str, features_dir: Path) -> dict[str, object]:
    """Return cached lightweight feature summary keyed by (mtime_ns, size)."""
    feat_path = features_dir / f"{track_id}.json"
    empty: dict[str, object] = {
        "has_vocal_pitch": False,
        "loudness_stems": frozenset(),
        "has_beats": False,
        "bpm": None,
    }
    try:
        st = feat_path.stat()
    except OSError:
        return empty
    key = (st.st_mtime_ns, st.st_size)
    with _FEATURE_SUMMARY_LOCK:
        cached = _FEATURE_SUMMARY_CACHE.get(feat_path)
        if cached and cached[0] == key[0] and cached[1] == key[1]:
            return cached[2]
    try:
        data = json.loads(feat_path.read_text(encoding="utf-8"))
    except Exception:
        return empty
    if not isinstance(data, dict):
        return empty
    loudness = data.get("loudness") if isinstance(data.get("loudness"), dict) else {}
    loudness_stems = frozenset(
        stem for stem in ALL_STEM_SOURCES if isinstance(loudness.get(stem), list) and len(loudness[stem]) > 0
    )
    beats = data.get("beats")
    has_beats = isinstance(beats, dict) and isinstance(beats.get("beat_times"), list)
    bpm: float | None = None
    if isinstance(beats, dict) and beats.get("bpm") is not None:
        try:
            bpm = float(beats["bpm"])
        except (TypeError, ValueError):
            bpm = None
    summary: dict[str, object] = {
        "has_vocal_pitch": bool(data.get("vocal_pitch")),
        "loudness_stems": loudness_stems,
        "has_beats": has_beats,
        "bpm": bpm,
    }
    with _FEATURE_SUMMARY_LOCK:
        _FEATURE_SUMMARY_CACHE[feat_path] = (key[0], key[1], summary)
    return summary


def _resolve_manifest_audio_file(raw_audio_path: str, track_id: str, audio_dir: Path) -> Path | None:
    """Resolve a track's local audio file path from a manifest row or audio_dir fallback."""
    audio_file: Path | None = None
    if raw_audio_path:
        candidate = Path(raw_audio_path)
        if not candidate.is_absolute():
            candidate_from_cwd = Path.cwd() / candidate
            candidate_from_audio = audio_dir / candidate.name
            if candidate.exists():
                audio_file = candidate
            elif candidate_from_cwd.exists():
                audio_file = candidate_from_cwd
            elif candidate_from_audio.exists():
                audio_file = candidate_from_audio
        elif candidate.exists():
            audio_file = candidate

    if audio_file is None and audio_dir.exists():
        for ext in AUDIO_EXTENSIONS:
            cand = audio_dir / f"{track_id}{ext}"
            if cand.exists() and cand.stat().st_size > 0:
                audio_file = cand
                break
    return audio_file


def discover_tracks(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    annotations_path: Path = DEFAULT_ANNOTATIONS_PATH,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> tuple[list[dict[str, object]], dict[str, Path]]:
    """Return track metadata list (for UI) and mapping from track_id -> local audio Path."""
    annotations = load_annotations_raw(annotations_path).get("tracks", {})
    predictions = load_predictions_raw(predictions_path).get("tracks", {})
    tracks: list[dict[str, object]] = []
    audio_map: dict[str, Path] = {}
    seen_ids: set[str] = set()

    # 1. Load tracks from manifest.csv (with rich Spotify metadata)
    if manifest_path.exists():
        df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        for _, row in df.iterrows():
            track_id = str(row.get("spotify_id", "")).strip()
            if not track_id:
                continue

            audio_file: Path | None = None
            raw_audio_path = str(row.get("audio_path", "")).strip()
            if raw_audio_path:
                candidate = Path(raw_audio_path)
                if not candidate.is_absolute():
                    candidate_from_cwd = Path.cwd() / candidate
                    candidate_from_audio = audio_dir / candidate.name
                    if candidate.exists():
                        audio_file = candidate
                    elif candidate_from_cwd.exists():
                        audio_file = candidate_from_cwd
                    elif candidate_from_audio.exists():
                        audio_file = candidate_from_audio
                elif candidate.exists():
                    audio_file = candidate

            if audio_file is None and audio_dir.exists():
                for ext in AUDIO_EXTENSIONS:
                    cand = audio_dir / f"{track_id}{ext}"
                    if cand.exists() and cand.stat().st_size > 0:
                        audio_file = cand
                        break

            if audio_file is None:
                continue

            seen_ids.add(track_id)
            audio_map[track_id] = audio_file.resolve()
            ann_entry = annotations.get(track_id) or {}
            pred_entry = predictions.get(track_id) if isinstance(predictions, dict) else None
            pred_entry = pred_entry if isinstance(pred_entry, dict) else {}
            items = ann_entry.get("items") or []
            available_stems = get_available_stems(track_id, stems_dir)
            avail_set = set(available_stems)
            summary = _get_feature_summary(track_id, features_dir)
            has_vocal_pitch = bool(summary["has_vocal_pitch"])
            loudness_stems = summary["loudness_stems"]
            tracks.append(
                {
                    "id": track_id,
                    "track_name": str(row.get("track_name", "")).strip() or audio_file.stem,
                    "artist_names": str(row.get("artist_names", "")).strip(),
                    "album_name": str(row.get("album_name", "")).strip(),
                    "playlists": [p for p in str(row.get("playlists", "")).split("|") if p],
                    "duration_s": _safe_float(row.get("spotify_duration_s")),
                    "match_status": str(row.get("match_status", "")).strip(),
                    "yt_video_id": str(row.get("yt_video_id", "")).strip(),
                    "audio_filename": audio_file.name,
                    "tier": ann_entry.get("tier"),
                    "predicted_tier": pred_entry.get("predicted_tier"),
                    "predicted_note": pred_entry.get("note", ""),
                    "predicted_source": pred_entry.get("source", ""),
                    "has_stems": has_vocal_pitch and "vocals" in avail_set and "instrumental" in avail_set,
                    "has_full_stems": has_vocal_pitch
                    and all(s in avail_set for s in ALL_STEM_SOURCES)
                    and all(s in loudness_stems for s in ALL_STEM_SOURCES),
                    "available_stems": available_stems,
                    "has_beats": bool(summary["has_beats"]),
                    "bpm": summary["bpm"],
                    "moment_count": sum(1 for i in items if i.get("type") == "moment"),
                    "section_count": sum(1 for i in items if i.get("type") == "section"),
                }
            )

    # 2. Also include any local audio files in audio_dir not present in manifest.csv
    if audio_dir.exists():
        for audio_file in sorted(audio_dir.iterdir()):
            if not audio_file.is_file() or audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            track_id = audio_file.stem
            if track_id in seen_ids:
                continue
            seen_ids.add(track_id)
            audio_map[track_id] = audio_file.resolve()
            ann_entry = annotations.get(track_id) or {}
            pred_entry = predictions.get(track_id) if isinstance(predictions, dict) else None
            pred_entry = pred_entry if isinstance(pred_entry, dict) else {}
            items = ann_entry.get("items") or []
            available_stems = get_available_stems(track_id, stems_dir)
            avail_set = set(available_stems)
            summary = _get_feature_summary(track_id, features_dir)
            has_vocal_pitch = bool(summary["has_vocal_pitch"])
            loudness_stems = summary["loudness_stems"]
            tracks.append(
                {
                    "id": track_id,
                    "track_name": audio_file.stem,
                    "artist_names": "Local audio file",
                    "album_name": "",
                    "playlists": ["local"],
                    "duration_s": None,
                    "match_status": "local",
                    "yt_video_id": "",
                    "audio_filename": audio_file.name,
                    "tier": ann_entry.get("tier"),
                    "predicted_tier": pred_entry.get("predicted_tier"),
                    "predicted_note": pred_entry.get("note", ""),
                    "predicted_source": pred_entry.get("source", ""),
                    "has_stems": has_vocal_pitch and "vocals" in avail_set and "instrumental" in avail_set,
                    "has_full_stems": has_vocal_pitch
                    and all(s in avail_set for s in ALL_STEM_SOURCES)
                    and all(s in loudness_stems for s in ALL_STEM_SOURCES),
                    "available_stems": available_stems,
                    "has_beats": bool(summary["has_beats"]),
                    "bpm": summary["bpm"],
                    "moment_count": sum(1 for i in items if i.get("type") == "moment"),
                    "section_count": sum(1 for i in items if i.get("type") == "section"),
                }
            )

    return tracks, audio_map


def _safe_float(val: object) -> float | None:
    try:
        text = str(val).strip()
        return float(text) if text else None
    except ValueError:
        return None


def _sanitize_wave_lab_payload(raw: dict) -> dict[str, object]:
    """Validate and normalize saved Wave Lab section experiment settings."""
    def _num(key: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            v = default
        return round(max(lo, min(hi, v)), 3)

    def _arr(key: str, lo: float, hi: float) -> list[float]:
        vals = raw.get(key)
        if not isinstance(vals, list):
            return []
        out: list[float] = []
        for x in vals[:32]:
            try:
                out.append(round(max(lo, min(hi, float(x))), 3))
            except (TypeError, ValueError):
                out.append(0.0)
        return out

    raw_layers = raw.get("suggested_layers") if isinstance(raw.get("suggested_layers"), dict) else {}
    suggested_layers = {}
    for lk in ("peak_lift", "belt_timbre", "fluid_pitch", "vocal_sustain", "soft_consonants"):
        try:
            lv = float(raw_layers.get(lk, 0.0))
        except (TypeError, ValueError):
            lv = 0.0
        suggested_layers[lk] = round(max(0.0, min(1.6, lv)), 3)

    return {
        "active_tab": "manual" if raw.get("active_tab") == "manual" else "suggested",
        "preset_id": str(raw.get("preset_id", ""))[:64],
        "prompt_note": str(raw.get("prompt_note", ""))[:1000],
        "suggested_layers": suggested_layers,
        "vocal_gain_db": _num("vocal_gain_db", 0.0, -18.0, 15.0),
        "inst_gain_db": _num("inst_gain_db", 0.0, -36.0, 12.0),
        "compression": _num("compression", 0.0, 0.0, 1.0),
        "gain_deltas_db": _arr("gain_deltas_db", -15.0, 15.0),
        "pitch_semitones": _num("pitch_semitones", 0.0, -12.0, 12.0),
        "pitch_deltas_st": _arr("pitch_deltas_st", -12.0, 12.0),
        "formant_semitones": _num("formant_semitones", 0.0, -6.0, 6.0),
        "effort": _num("effort", 0.0, -1.0, 1.0),
        "consonants": _num("consonants", 0.0, -1.0, 1.0),
        "air": _num("air", 0.0, -1.0, 1.0),
        "takeaway": str(raw.get("takeaway", ""))[:500],
        "updated_at": str(raw.get("updated_at", ""))[:64],
    }


def _sanitize_section_ratings(raw_ratings: object) -> list[dict[str, object]]:
    """Validate and normalize 10-second section like ratings (0-3 scale)."""
    if not isinstance(raw_ratings, list):
        return []
    cleaned: list[dict[str, object]] = []
    for pt in raw_ratings[:2000]:
        if not isinstance(pt, dict):
            continue
        try:
            time_s = round(max(0.0, float(pt.get("time", 0.0))), 3)
            start_s = round(max(0.0, float(pt.get("start", max(0.0, time_s - 5.0)))), 3)
            end_s = round(max(start_s, float(pt.get("end", time_s + 5.0))), 3)
            rating = int(round(float(pt.get("rating", 0))))
        except (TypeError, ValueError):
            continue
        rating = max(0, min(3, rating))
        cleaned.append(
            {
                "time": time_s,
                "start": start_s,
                "end": end_s,
                "rating": rating,
            }
        )
    cleaned.sort(key=lambda x: float(x["time"]))
    return cleaned


class ViewerApp:
    """Shared state for the local viewer HTTP server."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        audio_dir: Path = DEFAULT_AUDIO_DIR,
        annotations_path: Path = DEFAULT_ANNOTATIONS_PATH,
        stems_dir: Path = DEFAULT_STEMS_DIR,
        features_dir: Path = DEFAULT_FEATURES_DIR,
        predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    ) -> None:
        self.manifest_path = manifest_path
        self.audio_dir = audio_dir
        self.annotations_path = annotations_path
        self.stems_dir = stems_dir
        self.features_dir = features_dir
        self.predictions_path = predictions_path
        self.lock = threading.Lock()
        self._audio_map_lock = threading.Lock()
        self._audio_map_key: tuple[int, int, int, int] | None = None
        self._audio_map_cache: dict[str, Path] = {}
        self.extraction_jobs: dict[str, dict[str, str]] = {}
        self.beat_jobs: dict[str, dict[str, str]] = {}

    def _get_full_audio_map(self, force_refresh: bool = False) -> dict[str, Path]:
        """Lightweight cached mapping track_id -> full-mix audio Path without parsing JSON features."""
        try:
            m_st = self.manifest_path.stat()
            manifest_mtime_ns = m_st.st_mtime_ns
            manifest_size = m_st.st_size
        except OSError:
            manifest_mtime_ns = 0
            manifest_size = 0
        try:
            audio_dir_mtime_ns = self.audio_dir.stat().st_mtime_ns
        except OSError:
            audio_dir_mtime_ns = 0
        key = (manifest_mtime_ns, manifest_size, audio_dir_mtime_ns, 1 if self.audio_dir.exists() else 0)

        with self._audio_map_lock:
            if not force_refresh and self._audio_map_key == key:
                return self._audio_map_cache

            audio_map: dict[str, Path] = {}
            if self.manifest_path.exists():
                with self.manifest_path.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        track_id = str(row.get("spotify_id") or "").strip()
                        if not track_id:
                            continue
                        raw_audio_path = str(row.get("audio_path") or "").strip()
                        audio_file = _resolve_manifest_audio_file(raw_audio_path, track_id, self.audio_dir)
                        if audio_file is not None:
                            audio_map[track_id] = audio_file.resolve()

            if self.audio_dir.exists():
                for audio_file in sorted(self.audio_dir.iterdir()):
                    if not audio_file.is_file() or audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
                        continue
                    track_id = audio_file.stem
                    if track_id not in audio_map:
                        audio_map[track_id] = audio_file.resolve()

            self._audio_map_key = key
            self._audio_map_cache = audio_map
            return audio_map

    def get_tracks_and_map(self) -> tuple[list[dict[str, object]], dict[str, Path]]:
        with self.lock:
            return discover_tracks(
                self.manifest_path,
                self.audio_dir,
                self.annotations_path,
                self.stems_dir,
                self.features_dir,
                self.predictions_path,
            )

    def get_audio_path(self, track_id: str, source: str = "full") -> Path | None:
        if source in ALL_STEM_SOURCES:
            stem_path = get_stem_paths(track_id, self.stems_dir)[source]
            return stem_path.resolve() if stem_path.exists() and stem_path.stat().st_size > 0 else None
        if source == "full":
            path = self._get_full_audio_map().get(track_id)
            if path is None or not path.exists():
                path = self._get_full_audio_map(force_refresh=True).get(track_id)
            return path if path and path.exists() else None
        return None

    def get_features_status(self, track_id: str) -> dict[str, object]:
        with self.lock:
            stem_job = self.extraction_jobs.get(track_id)
            beat_job = self.beat_jobs.get(track_id)

        stems_ready = has_extracted_stems(track_id, self.stems_dir, self.features_dir)
        full_stems_ready = has_full_stems(track_id, self.stems_dir, self.features_dir)
        available_stems = get_available_stems(track_id, self.stems_dir)
        beats_ready = has_extracted_beats(track_id, self.features_dir)
        features = load_track_features(track_id, self.features_dir) if (stems_ready or beats_ready) else None
        if stems_ready and features and not isinstance(features.get("instrumental_pitch"), dict):
            try:
                features = ensure_instrumental_pitch(track_id, self.stems_dir, self.features_dir) or features
            except Exception:
                pass
        if stems_ready and features and not isinstance(features.get("vocal_energy"), dict):
            try:
                features = ensure_vocal_energy(track_id, self.stems_dir, self.features_dir) or features
            except Exception:
                pass
        if stems_ready and beats_ready and features and not isinstance(features.get("alt_tab"), dict):
            try:
                audio_path = self.get_audio_path(track_id, source="full")
                features = ensure_alt_tab_predictions(track_id, audio_path, self.stems_dir, self.features_dir) or features
            except Exception:
                pass
        if stems_ready and beats_ready and features:
            sm_obj = features.get("section_metrics") if isinstance(features.get("section_metrics"), dict) else {}
            beats_obj_sm = features.get("beats") if isinstance(features.get("beats"), dict) else {}
            has_drums_stem = "drums" in available_stems
            needs_section_metrics = has_drums_stem and (
                sm_obj.get("method") != SECTION_METRICS_METHOD
                or not isinstance(sm_obj.get("windows"), list)
                or len(sm_obj.get("windows") or []) == 0
                or beats_obj_sm.get("felt_method") != FELT_BEATS_DRUM_METHOD
            )
            if needs_section_metrics:
                try:
                    audio_path = self.get_audio_path(track_id, source="full")
                    features = ensure_section_metrics(track_id, audio_path, self.stems_dir, self.features_dir) or features
                except Exception:
                    pass
        if stems_ready and features and isinstance(features.get("vocal_pitch"), dict):
            vc_obj = features.get("vocal_contour") if isinstance(features.get("vocal_contour"), dict) else {}
            if vc_obj.get("method") != VOCAL_CONTOUR_METHOD or not isinstance(vc_obj.get("points"), list):
                try:
                    features = ensure_vocal_contour(track_id, self.stems_dir, self.features_dir) or features
                except Exception:
                    pass
        if stems_ready and features and "drums" in available_stems:
            dp_obj = features.get("drum_patterns") if isinstance(features.get("drum_patterns"), dict) else {}
            if dp_obj.get("method") != DRUM_PATTERN_METHOD or not isinstance(dp_obj.get("hits"), list):
                try:
                    features = ensure_drum_patterns(track_id, self.stems_dir, self.features_dir) or features
                except Exception:
                    pass
        if stems_ready and features and (
            "instrumental" in available_stems
            or any(s in available_stems for s in ("bass", "guitar", "piano", "other"))
        ):
            cf_obj = features.get("chord_flow") if isinstance(features.get("chord_flow"), dict) else {}
            if cf_obj.get("method") != CHORD_FLOW_METHOD or not isinstance(cf_obj.get("bins"), list):
                try:
                    features = ensure_chord_flow(track_id, self.stems_dir, self.features_dir) or features
                except Exception:
                    pass
        if beats_ready and features:
            beats_obj = features.get("beats") if isinstance(features.get("beats"), dict) else {}
            needs_felt = (
                not isinstance(beats_obj.get("felt_strength"), list)
                or len(beats_obj.get("felt_strength") or []) != len(beats_obj.get("beat_times") or [])
                or beats_obj.get("felt_method") not in ("hpss_kick_snap_v1", FELT_BEATS_DRUM_METHOD)
                or (stems_ready and beats_obj.get("felt_source") not in ("drums", "instrumental"))
            )
            if needs_felt:
                try:
                    audio_path = self.get_audio_path(track_id, source="full")
                    features = ensure_felt_beats(track_id, audio_path, self.stems_dir, self.features_dir) or features
                except Exception:
                    pass

        if stem_job and stem_job.get("status") == "processing":
            stem_status = "processing"
            stem_msg = stem_job.get("message", "Extracting stems...")
        elif stem_job and stem_job.get("status") == "error":
            stem_status = "error"
            stem_msg = stem_job.get("message", "Extraction failed")
        elif stems_ready:
            stem_status = "ready"
            stem_msg = "Ready"
        else:
            stem_status = "missing"
            stem_msg = "Stems not extracted yet"

        if beat_job and beat_job.get("status") == "processing":
            beats_status = "processing"
            beats_msg = beat_job.get("message", "Tracking beats...")
        elif beat_job and beat_job.get("status") == "error":
            beats_status = "error"
            beats_msg = beat_job.get("message", "Beat tracking failed")
        elif beats_ready:
            beats_status = "ready"
            beats_msg = "Ready"
        else:
            beats_status = "missing"
            beats_msg = "Beats not extracted yet"

        return {
            "track_id": track_id,
            "status": stem_status,
            "message": stem_msg,
            "has_stems": stems_ready,
            "has_full_stems": full_stems_ready,
            "available_stems": available_stems,
            "has_beats": beats_ready,
            "beats_status": beats_status,
            "beats_message": beats_msg,
            "features": features,
        }

    def start_beat_extraction(self, track_id: str, force: bool = False) -> dict[str, object]:
        _, audio_map = self.get_tracks_and_map()
        audio_path = audio_map.get(track_id)
        if not audio_path or not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for track {track_id}")

        with self.lock:
            job = self.beat_jobs.get(track_id)
            if job and job.get("status") == "processing":
                return {
                    "track_id": track_id,
                    "beats_status": "processing",
                    "beats_message": job.get("message", "Tracking beats..."),
                }
            if not force and has_extracted_beats(track_id, self.features_dir):
                return {
                    "track_id": track_id,
                    "beats_status": "ready",
                    "beats_message": "Already extracted",
                }
            self.beat_jobs[track_id] = {
                "status": "processing",
                "message": "Starting Beat This! neural beat tracker...",
            }

        def worker() -> None:
            def on_progress(msg: str) -> None:
                with self.lock:
                    self.beat_jobs[track_id] = {"status": "processing", "message": msg}

            try:
                extract_beats_for_track(
                    audio_path=audio_path,
                    track_id=track_id,
                    features_dir=self.features_dir,
                    progress_cb=on_progress,
                )
                with self.lock:
                    self.beat_jobs[track_id] = {"status": "ready", "message": "Done"}
            except Exception as exc:
                with self.lock:
                    self.beat_jobs[track_id] = {"status": "error", "message": str(exc)}

        threading.Thread(target=worker, daemon=True).start()
        return {
            "track_id": track_id,
            "beats_status": "processing",
            "beats_message": "Starting Beat This! neural beat tracker...",
        }

    def start_extraction(self, track_id: str, force: bool = False) -> dict[str, object]:
        _, audio_map = self.get_tracks_and_map()
        audio_path = audio_map.get(track_id)
        if not audio_path or not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for track {track_id}")

        with self.lock:
            job = self.extraction_jobs.get(track_id)
            if job and job.get("status") == "processing":
                return {
                    "track_id": track_id,
                    "status": "processing",
                    "message": job.get("message", "Extracting stems..."),
                }
            if not force and has_full_stems(track_id, self.stems_dir, self.features_dir):
                return {
                    "track_id": track_id,
                    "status": "ready",
                    "message": "Already extracted",
                }
            self.extraction_jobs[track_id] = {
                "status": "processing",
                "message": "Starting htdemucs_6s (6 stems) + neural pitch tracker...",
            }

        def worker() -> None:
            def on_progress(msg: str) -> None:
                with self.lock:
                    self.extraction_jobs[track_id] = {"status": "processing", "message": msg}

            try:
                separate_and_analyze_track(
                    audio_path=audio_path,
                    track_id=track_id,
                    stems_dir=self.stems_dir,
                    features_dir=self.features_dir,
                    progress_cb=on_progress,
                )
                with self.lock:
                    self.extraction_jobs[track_id] = {"status": "ready", "message": "Done"}
            except Exception as exc:
                with self.lock:
                    self.extraction_jobs[track_id] = {"status": "error", "message": str(exc)}

        threading.Thread(target=worker, daemon=True).start()
        return {
            "track_id": track_id,
            "status": "processing",
            "message": "Starting htdemucs_6s (6 stems) + neural pitch tracker...",
        }

    def get_track_annotations(self, track_id: str) -> dict:
        with self.lock:
            raw = load_annotations_raw(self.annotations_path)
            entry = raw.get("tracks", {}).get(track_id) or {}
            pred = get_track_prediction(track_id, self.predictions_path)
            return {
                "track_id": track_id,
                "tier": entry.get("tier"),
                "predicted_tier": pred.get("predicted_tier"),
                "predicted_note": pred.get("note", ""),
                "predicted_source": pred.get("source", ""),
                "track_note": entry.get("track_note", ""),
                "items": entry.get("items", []),
                "section_ratings": entry.get("section_ratings", []),
            }

    def get_all_predictions(self) -> dict[str, object]:
        with self.lock:
            return load_predictions_raw(self.predictions_path)

    def get_track_prediction(self, track_id: str) -> dict[str, object]:
        with self.lock:
            return get_track_prediction(track_id, self.predictions_path)

    def save_track_prediction(self, track_id: str, payload: dict) -> dict[str, object]:
        with self.lock:
            tracks, _ = discover_tracks(
                self.manifest_path,
                self.audio_dir,
                self.annotations_path,
                self.stems_dir,
                self.features_dir,
                self.predictions_path,
            )
            meta = next((t for t in tracks if t["id"] == track_id), {})
            raw_tier = payload.get("predicted_tier") if "predicted_tier" in payload else payload.get("tier")
            note = payload.get("note") if "note" in payload else None
            source = payload.get("source") if "source" in payload else None
            return set_track_prediction(
                track_id,
                raw_tier,
                note=None if note is None else str(note),
                source=None if source is None else str(source),
                track_name=str(meta.get("track_name", "")) or None,
                artist_names=str(meta.get("artist_names", "")) or None,
                predictions_path=self.predictions_path,
            )

    def save_track_predictions_bulk(self, payload: dict) -> dict[str, object]:
        with self.lock:
            tracks, _ = discover_tracks(
                self.manifest_path,
                self.audio_dir,
                self.annotations_path,
                self.stems_dir,
                self.features_dir,
                self.predictions_path,
            )
            meta_index = {
                str(t["id"]): {
                    "track_name": str(t.get("track_name", "")),
                    "artist_names": str(t.get("artist_names", "")),
                }
                for t in tracks
            }
            if isinstance(payload.get("tracks"), dict):
                mapping = payload["tracks"]
            elif isinstance(payload.get("predictions"), dict):
                mapping = payload["predictions"]
            else:
                raise ValueError("Payload must include a `tracks` or `predictions` dict")
            replace = bool(payload.get("replace", False))
            source = payload.get("source")
            updated = set_track_predictions(
                mapping,
                source=None if source is None else str(source),
                replace=replace,
                predictions_path=self.predictions_path,
                manifest_meta=meta_index,
            )
            return {"version": 1, "tracks": updated}

    def save_track_annotations(self, track_id: str, payload: dict) -> dict:
        with self.lock:
            tracks, _ = discover_tracks(
                self.manifest_path,
                self.audio_dir,
                self.annotations_path,
                self.stems_dir,
                self.features_dir,
                self.predictions_path,
            )
            meta = next((t for t in tracks if t["id"] == track_id), {})
            raw = load_annotations_raw(self.annotations_path)
            tracks_dict = raw.setdefault("tracks", {})

            raw_tier = payload.get("tier")
            tier: str | None = None
            if raw_tier is not None and str(raw_tier).strip() != "":
                val = str(raw_tier).strip().upper()
                if val not in VALID_TIERS:
                    raise ValueError(f"`tier` must be one of {', '.join(VALID_TIERS)}")
                tier = val

            items = payload.get("items", [])
            if not isinstance(items, list):
                raise ValueError("`items` must be a list")

            cleaned_items: list[dict[str, object]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type", "")).strip()
                if item_type == "moment":
                    cleaned_items.append(
                        {
                            "id": str(item.get("id", "")),
                            "type": "moment",
                            "time": round(float(item.get("time", 0.0)), 3),
                            "note": str(item.get("note", "")),
                            "created_at": str(item.get("created_at", "")),
                        }
                    )
                elif item_type == "section":
                    start = float(item.get("start", 0.0))
                    end = float(item.get("end", start))
                    if end < start:
                        start, end = end, start
                    sec_obj: dict[str, object] = {
                        "id": str(item.get("id", "")),
                        "type": "section",
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "note": str(item.get("note", "")),
                        "created_at": str(item.get("created_at", "")),
                    }
                    raw_lab = item.get("wave_lab")
                    if isinstance(raw_lab, dict):
                        sec_obj["wave_lab"] = _sanitize_wave_lab_payload(raw_lab)
                    cleaned_items.append(sec_obj)

            existing_entry = tracks_dict.get(track_id) if isinstance(tracks_dict.get(track_id), dict) else {}
            if "section_ratings" in payload:
                cleaned_ratings = _sanitize_section_ratings(payload.get("section_ratings"))
            else:
                cleaned_ratings = _sanitize_section_ratings(existing_entry.get("section_ratings"))

            track_record: dict[str, object] = {
                "track_name": meta.get("track_name", ""),
                "artist_names": meta.get("artist_names", ""),
                "playlists": "|".join(meta.get("playlists", []))
                if isinstance(meta.get("playlists"), list)
                else str(meta.get("playlists", "")),
                "tier": tier,
                "track_note": str(payload.get("track_note", "")),
                "items": cleaned_items,
            }
            if cleaned_ratings:
                track_record["section_ratings"] = cleaned_ratings

            tracks_dict[track_id] = track_record
            save_annotations_raw(raw, self.annotations_path)
            return {
                "track_id": track_id,
                "tier": tier,
                "track_note": tracks_dict[track_id]["track_note"],
                "items": cleaned_items,
                "section_ratings": cleaned_ratings,
            }


def make_handler(app: ViewerApp) -> type[BaseHTTPRequestHandler]:
    class ViewerRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Keep terminal output quiet unless there is an error
            pass

        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file_bytes(self, content: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _stream_audio(self, file_path: Path) -> None:
            st = file_path.stat()
            file_size = st.st_size
            etag = f'"{st.st_mtime_ns:x}-{file_size:x}"'
            ext = file_path.suffix.lower()
            content_type = MIME_OVERRIDES.get(ext) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

            range_header = self.headers.get("Range")
            if range_header:
                match = _RANGE_RE.match(range_header.strip())
                if not match:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                start_str, end_str = match.groups()
                if start_str == "" and end_str != "":
                    suffix_len = int(end_str)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(start_str) if start_str else 0
                    end = int(end_str) if end_str else file_size - 1
                if start >= file_size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                length = end - start + 1

                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()

                with file_path.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            else:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                with file_path.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                    return
                self._send_file_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/tracks":
                tracks, _ = app.get_tracks_and_map()
                self._send_json(
                    {
                        "tracks": tracks,
                        "manifest_path": str(app.manifest_path),
                        "audio_dir": str(app.audio_dir),
                        "annotations_path": str(app.annotations_path),
                        "predictions_path": str(app.predictions_path),
                    }
                )
                return

            if path == "/api/predictions":
                self._send_json(app.get_all_predictions())
                return

            if path.startswith("/api/predictions/"):
                track_id = unquote(path.removeprefix("/api/predictions/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(app.get_track_prediction(track_id))
                return

            if path.startswith("/api/annotations/"):
                track_id = unquote(path.removeprefix("/api/annotations/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(app.get_track_annotations(track_id))
                return

            if path.startswith("/api/features/"):
                track_id = unquote(path.removeprefix("/api/features/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(app.get_features_status(track_id))
                return

            if path.startswith("/api/wave-lab/"):
                track_id = unquote(path.removeprefix("/api/wave-lab/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                qs = parse_qs(parsed.query)
                try:
                    start_s = float((qs.get("start") or ["0"])[0])
                    end_s = float((qs.get("end") or ["10"])[0])
                    num_points = int((qs.get("points") or [str(DEFAULT_NUM_POINTS)])[0])
                except ValueError:
                    self._send_json({"error": "Invalid start/end/points query params"}, HTTPStatus.BAD_REQUEST)
                    return
                if end_s <= start_s:
                    end_s = start_s + 1.0
                if end_s - start_s > 60.0:
                    end_s = start_s + 60.0
                vocals_path = app.get_audio_path(track_id, source="vocals")
                inst_path = app.get_audio_path(track_id, source="instrumental")
                if not vocals_path or not inst_path:
                    self._send_json(
                        {"error": "Vocals and instrumental stems are required", "needs_stems": True},
                        HTTPStatus.CONFLICT,
                    )
                    return
                try:
                    feats = load_track_features(track_id, app.features_dir)
                    payload = inspect_section(
                        vocals_path=vocals_path,
                        instrumental_path=inst_path,
                        start_s=start_s,
                        end_s=end_s,
                        track_id=track_id,
                        features=feats,
                        num_points=num_points,
                    )
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path.startswith("/api/audio/"):
                track_id = unquote(path.removeprefix("/api/audio/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                qs = parse_qs(parsed.query)
                source = (qs.get("source") or ["full"])[0]
                if source != "full" and source not in ALL_STEM_SOURCES:
                    self._send_json({"error": "Invalid audio source"}, HTTPStatus.BAD_REQUEST)
                    return
                audio_path = app.get_audio_path(track_id, source=source)
                if not audio_path or not audio_path.exists():
                    self._send_json({"error": f"Audio file not found for source={source}"}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    self._stream_audio(audio_path)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/extract/"):
                track_id = unquote(path.removeprefix("/api/extract/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                qs = parse_qs(parsed.query)
                force = (qs.get("force") or ["false"])[0].lower() in ("1", "true", "yes")
                try:
                    res = app.start_extraction(track_id, force=force)
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(res, HTTPStatus.ACCEPTED if res.get("status") == "processing" else HTTPStatus.OK)
                return

            if path.startswith("/api/extract-beats/"):
                track_id = unquote(path.removeprefix("/api/extract-beats/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                qs = parse_qs(parsed.query)
                force = (qs.get("force") or ["false"])[0].lower() in ("1", "true", "yes")
                try:
                    res = app.start_beat_extraction(track_id, force=force)
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(res, HTTPStatus.ACCEPTED if res.get("beats_status") == "processing" else HTTPStatus.OK)
                return

            if path.startswith("/api/wave-lab/") and path.endswith("/render"):
                track_id = unquote(path.removeprefix("/api/wave-lab/").removesuffix("/render"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                vocals_path = app.get_audio_path(track_id, source="vocals")
                inst_path = app.get_audio_path(track_id, source="instrumental")
                if not vocals_path or not inst_path:
                    self._send_json(
                        {"error": "Vocals and instrumental stems are required", "needs_stems": True},
                        HTTPStatus.CONFLICT,
                    )
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                    start_s = float(body.get("start", 0.0))
                    end_s = float(body.get("end", start_s + 5.0))
                    if end_s <= start_s:
                        end_s = start_s + 1.0
                    if end_s - start_s > 60.0:
                        end_s = start_s + 60.0
                    params = body.get("params") if isinstance(body.get("params"), dict) else {}
                    feats = load_track_features(track_id, app.features_dir)
                    wav_bytes = render_section_wav(
                        vocals_path=vocals_path,
                        instrumental_path=inst_path,
                        start_s=start_s,
                        end_s=end_s,
                        params=params,
                        track_id=track_id,
                        features=feats,
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self._send_file_bytes(wav_bytes, "audio/wav")
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/predictions":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(body.decode("utf-8"))
                    saved = app.save_track_predictions_bulk(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(saved)
                return

            if path.startswith("/api/predictions/"):
                track_id = unquote(path.removeprefix("/api/predictions/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(body.decode("utf-8"))
                    saved = app.save_track_prediction(track_id, payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(saved)
                return

            if path.startswith("/api/annotations/"):
                track_id = unquote(path.removeprefix("/api/annotations/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                try:
                    payload = json.loads(body.decode("utf-8"))
                    saved = app.save_track_annotations(track_id, payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(saved)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/predictions/"):
                track_id = unquote(path.removeprefix("/api/predictions/"))
                if not _SAFE_ID_RE.fullmatch(track_id):
                    self._send_json({"error": "Invalid track id"}, HTTPStatus.BAD_REQUEST)
                    return
                saved = app.save_track_prediction(track_id, {"predicted_tier": None})
                self._send_json(saved)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ViewerRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    annotations_path: Path = DEFAULT_ANNOTATIONS_PATH,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> ThreadingHTTPServer:
    app = ViewerApp(
        manifest_path=manifest_path,
        audio_dir=audio_dir,
        annotations_path=annotations_path,
        stems_dir=stems_dir,
        features_dir=features_dir,
        predictions_path=predictions_path,
    )
    return ThreadingHTTPServer((host, port), make_handler(app))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="annotate-tracks",
        description="Run the local audio player & moment/section annotator UI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to manifest.csv.")
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR, help="Path to local audio directory.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH, help="Path to annotations.json.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH, help="Path to predictions.json.")
    parser.add_argument("--stems-dir", type=Path, default=DEFAULT_STEMS_DIR, help="Path to separated audio stems directory.")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR, help="Path to extracted feature JSON directory.")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the browser.")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        manifest_path=args.manifest,
        audio_dir=args.audio_dir,
        annotations_path=args.annotations,
        stems_dir=args.stems_dir,
        features_dir=args.features_dir,
        predictions_path=args.predictions,
    )
    url = f"http://{args.host}:{server.server_port}"
    print(f"Track Annotator running at {url}")
    print(f"  Audio dir  : {args.audio_dir.resolve()}")
    print(f"  Manifest   : {args.manifest.resolve()}")
    print(f"  Annotations: {args.annotations.resolve()}")
    print(f"  Predictions: {args.predictions.resolve()}")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Track Annotator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
