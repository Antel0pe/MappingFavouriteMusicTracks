"""Per-track tier prediction storage, Python API, and CLI."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mapping_favourite_music_tracks.ingest import DEFAULT_DATA_DIR, DEFAULT_MANIFEST_PATH

DEFAULT_PREDICTIONS_PATH = DEFAULT_DATA_DIR / "predictions.json"
VALID_TIERS = ("S", "A", "B", "C", "D", "F")
TIER_RANK = {"S": 5, "A": 4, "B": 3, "C": 2, "D": 1, "F": 0}


def normalize_tier(raw_tier: object) -> str | None:
    """Validate and normalize a tier letter (S/A/B/C/D/F) or return None if empty."""
    if raw_tier is None:
        return None
    text = str(raw_tier).strip().upper()
    if not text:
        return None
    if text not in VALID_TIERS:
        raise ValueError(f"`predicted_tier` must be one of {', '.join(VALID_TIERS)} (got {raw_tier!r})")
    return text


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_entry(raw_entry: object) -> dict[str, object] | None:
    """Normalize a single track prediction entry (accepts string shorthand or dict)."""
    if raw_entry is None:
        return None
    if isinstance(raw_entry, str):
        tier = normalize_tier(raw_entry)
        if tier is None:
            return None
        return {
            "predicted_tier": tier,
            "note": "",
            "source": "",
            "updated_at": "",
        }
    if not isinstance(raw_entry, dict):
        return None
    raw_tier = raw_entry.get("predicted_tier")
    if raw_tier is None:
        raw_tier = raw_entry.get("tier")
    try:
        tier = normalize_tier(raw_tier)
    except ValueError:
        return None
    if tier is None:
        return None
    entry: dict[str, object] = {
        "predicted_tier": tier,
        "note": str(raw_entry.get("note", "") or ""),
        "source": str(raw_entry.get("source", "") or ""),
        "updated_at": str(raw_entry.get("updated_at", "") or ""),
    }
    if raw_entry.get("track_name"):
        entry["track_name"] = str(raw_entry["track_name"])
    if raw_entry.get("artist_names"):
        entry["artist_names"] = str(raw_entry["artist_names"])
    return entry


def load_predictions_raw(predictions_path: Path = DEFAULT_PREDICTIONS_PATH) -> dict[str, object]:
    """Load the raw predictions JSON dict from disk, normalizing entries."""
    if not predictions_path.exists():
        return {"version": 1, "tracks": {}}
    try:
        data = json.loads(predictions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "tracks": {}}
    if not isinstance(data, dict):
        return {"version": 1, "tracks": {}}

    raw_tracks = data.get("tracks")
    if not isinstance(raw_tracks, dict):
        raw_tracks = {}

    normalized_tracks: dict[str, dict[str, object]] = {}
    for track_id, raw_entry in raw_tracks.items():
        if not isinstance(track_id, str) or not track_id.strip():
            continue
        norm = _normalize_entry(raw_entry)
        if norm is not None:
            normalized_tracks[track_id.strip()] = norm

    return {
        "version": int(data.get("version", 1) or 1),
        "tracks": normalized_tracks,
    }


def save_predictions_raw(data: dict[str, object], predictions_path: Path = DEFAULT_PREDICTIONS_PATH) -> None:
    """Atomically write predictions JSON to disk."""
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = predictions_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(predictions_path)


def get_track_prediction(
    track_id: str,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> dict[str, object]:
    """Get a single track's prediction payload."""
    raw = load_predictions_raw(predictions_path)
    tracks = raw.get("tracks") or {}
    entry = tracks.get(track_id) if isinstance(tracks, dict) else None
    if not isinstance(entry, dict):
        return {
            "track_id": track_id,
            "predicted_tier": None,
            "note": "",
            "source": "",
            "updated_at": "",
        }
    return {
        "track_id": track_id,
        "predicted_tier": entry.get("predicted_tier"),
        "note": entry.get("note", ""),
        "source": entry.get("source", ""),
        "updated_at": entry.get("updated_at", ""),
    }


def set_track_prediction(
    track_id: str,
    predicted_tier: str | None,
    *,
    note: str | None = None,
    source: str | None = None,
    track_name: str | None = None,
    artist_names: str | None = None,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> dict[str, object]:
    """Set or clear (`predicted_tier=None`) a single track's predicted tier."""
    tid = str(track_id).strip()
    if not tid:
        raise ValueError("`track_id` must be non-empty")

    tier = normalize_tier(predicted_tier)
    raw = load_predictions_raw(predictions_path)
    tracks = raw["tracks"]
    assert isinstance(tracks, dict)

    if tier is None:
        tracks.pop(tid, None)
        save_predictions_raw(raw, predictions_path)
        return {
            "track_id": tid,
            "predicted_tier": None,
            "note": "",
            "source": "",
            "updated_at": "",
        }

    existing = tracks.get(tid) if isinstance(tracks.get(tid), dict) else {}
    record: dict[str, object] = {
        "predicted_tier": tier,
        "note": str(note) if note is not None else str(existing.get("note", "")),
        "source": str(source) if source is not None else str(existing.get("source", "")),
        "updated_at": _utc_now_iso(),
    }
    resolved_name = track_name if track_name is not None else existing.get("track_name")
    resolved_artist = artist_names if artist_names is not None else existing.get("artist_names")
    if resolved_name:
        record["track_name"] = str(resolved_name)
    if resolved_artist:
        record["artist_names"] = str(resolved_artist)

    tracks[tid] = record
    save_predictions_raw(raw, predictions_path)
    return {
        "track_id": tid,
        "predicted_tier": record["predicted_tier"],
        "note": record["note"],
        "source": record["source"],
        "updated_at": record["updated_at"],
    }


def set_track_predictions(
    predictions: dict[str, object],
    *,
    source: str | None = None,
    replace: bool = False,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    manifest_meta: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, object]]:
    """Bulk set/update predicted tiers for multiple tracks.

    `predictions` maps `track_id` to either:
      - a tier letter string (`"S"`, `"A"`, `"B"`, `"C"`, `"D"`, `"F"`),
      - a dict with `{"predicted_tier": "A", "note": "...", "source": "..."}`, or
      - `None` / `""` to clear that track's prediction.
    """
    if not isinstance(predictions, dict):
        raise ValueError("`predictions` must be a mapping of track_id -> tier or dict")

    raw = {"version": 1, "tracks": {}} if replace else load_predictions_raw(predictions_path)
    tracks = raw["tracks"]
    assert isinstance(tracks, dict)
    now = _utc_now_iso()

    for raw_tid, value in predictions.items():
        tid = str(raw_tid).strip()
        if not tid:
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            tracks.pop(tid, None)
            continue

        existing = tracks.get(tid) if isinstance(tracks.get(tid), dict) else {}
        if isinstance(value, str):
            tier = normalize_tier(value)
            note = str(existing.get("note", ""))
            entry_source = str(source) if source is not None else str(existing.get("source", ""))
            track_name = existing.get("track_name")
            artist_names = existing.get("artist_names")
        elif isinstance(value, dict):
            raw_tier = value.get("predicted_tier") if "predicted_tier" in value else value.get("tier")
            tier = normalize_tier(raw_tier)
            if tier is None:
                tracks.pop(tid, None)
                continue
            note = str(value.get("note", existing.get("note", "")) or "")
            if "source" in value and value["source"] is not None:
                entry_source = str(value["source"])
            elif source is not None:
                entry_source = str(source)
            else:
                entry_source = str(existing.get("source", ""))
            track_name = value.get("track_name") or existing.get("track_name")
            artist_names = value.get("artist_names") or existing.get("artist_names")
        else:
            raise ValueError(f"Unsupported prediction value for {tid}: {value!r}")

        if manifest_meta and tid in manifest_meta:
            track_name = track_name or manifest_meta[tid].get("track_name", "")
            artist_names = artist_names or manifest_meta[tid].get("artist_names", "")

        record: dict[str, object] = {
            "predicted_tier": tier,
            "note": note,
            "source": entry_source,
            "updated_at": now,
        }
        if track_name:
            record["track_name"] = str(track_name)
        if artist_names:
            record["artist_names"] = str(artist_names)
        tracks[tid] = record

    save_predictions_raw(raw, predictions_path)
    return tracks


def load_track_predictions(predictions_path: Path = DEFAULT_PREDICTIONS_PATH) -> pd.DataFrame:
    """Load all saved track predictions as a tidy pandas DataFrame for notebooks."""
    raw = load_predictions_raw(predictions_path)
    tracks = raw.get("tracks") or {}
    rows: list[dict[str, object]] = []
    if isinstance(tracks, dict):
        for track_id, entry in tracks.items():
            if not isinstance(entry, dict):
                continue
            tier = entry.get("predicted_tier")
            rows.append(
                {
                    "track_id": track_id,
                    "track_name": entry.get("track_name", ""),
                    "artist_names": entry.get("artist_names", ""),
                    "predicted_tier": tier,
                    "predicted_tier_rank": TIER_RANK.get(str(tier)) if tier else None,
                    "note": entry.get("note", ""),
                    "source": entry.get("source", ""),
                    "updated_at": entry.get("updated_at", ""),
                }
            )
    cols = [
        "track_id",
        "track_name",
        "artist_names",
        "predicted_tier",
        "predicted_tier_rank",
        "note",
        "source",
        "updated_at",
    ]
    return pd.DataFrame(rows, columns=cols)


def _load_manifest_index(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, dict[str, str]]:
    """Build track_id -> {track_name, artist_names} lookup from manifest.csv."""
    index: dict[str, dict[str, str]] = {}
    if not manifest_path.exists():
        return index
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tid = str(row.get("spotify_id", "")).strip()
            if not tid:
                continue
            index[tid] = {
                "track_name": str(row.get("track_name", "")).strip(),
                "artist_names": str(row.get("artist_names", "")).strip(),
            }
    return index


def resolve_track_id(
    query: str,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> tuple[str, str, str]:
    """Resolve a track_id or track name query against manifest.csv.

    Returns (track_id, track_name, artist_names).
    """
    q = query.strip()
    if not q:
        raise ValueError("Track identifier cannot be empty")
    index = _load_manifest_index(manifest_path)
    if q in index:
        meta = index[q]
        return q, meta["track_name"], meta["artist_names"]

    q_lower = q.lower()
    exact_matches = [
        (tid, meta)
        for tid, meta in index.items()
        if meta["track_name"].lower() == q_lower
        or f"{meta['artist_names']} - {meta['track_name']}".lower() == q_lower
    ]
    if len(exact_matches) == 1:
        tid, meta = exact_matches[0]
        return tid, meta["track_name"], meta["artist_names"]

    partial_matches = [
        (tid, meta)
        for tid, meta in index.items()
        if q_lower in meta["track_name"].lower()
        or q_lower in f"{meta['artist_names']} {meta['track_name']}".lower()
    ]
    if len(partial_matches) == 1:
        tid, meta = partial_matches[0]
        return tid, meta["track_name"], meta["artist_names"]
    if len(partial_matches) > 1:
        choices = "\n".join(
            f"  - {tid}: {m['artist_names']} — {m['track_name']}" for tid, m in partial_matches[:10]
        )
        raise ValueError(f"Ambiguous track query {query!r}; matches:\n{choices}")

    # Allow setting by raw track_id even if not in manifest (e.g. local audio file)
    return q, "", ""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="predict-tiers",
        description="Set, import, list, or clear per-track predicted tiers (stored in data/predictions.json).",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help="Path to predictions.json (default: data/predictions.json).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to manifest.csv for resolving track names (default: data/manifest.csv).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_set = sub.add_parser("set", help="Set the predicted tier for one track (by Spotify ID or track name).")
    p_set.add_argument("track", help="Track ID or unique track name.")
    p_set.add_argument("tier", choices=VALID_TIERS, type=str.upper, help="Predicted tier (S/A/B/C/D/F).")
    p_set.add_argument("--note", default=None, help="Optional explanation/note for the prediction.")
    p_set.add_argument("--source", default=None, help="Optional model or source label.")

    p_clear = sub.add_parser("clear", help="Clear the predicted tier for one track.")
    p_clear.add_argument("track", help="Track ID or unique track name.")

    p_list = sub.add_parser("list", help="List all saved track predictions.")
    p_list.add_argument("--tier", choices=VALID_TIERS, type=str.upper, default=None, help="Filter by predicted tier.")

    p_import = sub.add_parser("import-json", help="Bulk import predictions from a JSON file.")
    p_import.add_argument("file", type=Path, help="JSON file mapping track_id -> tier or {predicted_tier, note, source}.")
    p_import.add_argument("--source", default=None, help="Default source label for imported entries.")
    p_import.add_argument("--replace", action="store_true", help="Replace existing predictions instead of merging.")

    args = parser.parse_args(argv)

    try:
        if args.command == "set":
            tid, name, artist = resolve_track_id(args.track, args.manifest)
            res = set_track_prediction(
                tid,
                args.tier,
                note=args.note,
                source=args.source,
                track_name=name or None,
                artist_names=artist or None,
                predictions_path=args.predictions,
            )
            label = f"{artist} — {name}" if name else tid
            print(f"Set predicted tier {res['predicted_tier']} for {label} ({tid})")
        elif args.command == "clear":
            tid, name, artist = resolve_track_id(args.track, args.manifest)
            set_track_prediction(tid, None, predictions_path=args.predictions)
            label = f"{artist} — {name}" if name else tid
            print(f"Cleared predicted tier for {label} ({tid})")
        elif args.command == "list":
            df = load_track_predictions(args.predictions)
            if args.tier:
                df = df[df["predicted_tier"] == args.tier]
            if df.empty:
                print("No predictions saved.")
                return
            df = df.sort_values(by=["predicted_tier_rank", "track_name"], ascending=[False, True])
            for _, row in df.iterrows():
                name = row["track_name"] or row["track_id"]
                artist = f"{row['artist_names']} — " if row["artist_names"] else ""
                note = f"  ({row['note']})" if row["note"] else ""
                print(f"[{row['predicted_tier']}] {artist}{name} [{row['track_id']}]{note}")
        elif args.command == "import-json":
            payload = json.loads(args.file.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("tracks"), dict):
                mapping = payload["tracks"]
            elif isinstance(payload, dict) and isinstance(payload.get("predictions"), dict):
                mapping = payload["predictions"]
            elif isinstance(payload, dict):
                mapping = payload
            else:
                raise ValueError("JSON file must contain an object mapping track_id -> tier or prediction dict")
            manifest_idx = _load_manifest_index(args.manifest)
            updated = set_track_predictions(
                mapping,
                source=args.source,
                replace=args.replace,
                predictions_path=args.predictions,
                manifest_meta=manifest_idx,
            )
            print(f"Saved {len(updated)} total predictions to {args.predictions}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
