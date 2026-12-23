"""Mapping Favourite Music Tracks."""

from mapping_favourite_music_tracks.audio_analysis import (
    ensure_section_metrics,
    extract_beats_for_track,
    load_track_features,
    separate_and_analyze_track,
)
from mapping_favourite_music_tracks.ingest import (
    download_tracks,
    load_exportify_csvs,
    match_playlists,
    print_status,
)
from mapping_favourite_music_tracks.predictions import (
    get_track_prediction,
    load_track_predictions,
    set_track_prediction,
    set_track_predictions,
)
from mapping_favourite_music_tracks.viewer import (
    load_annotations,
    load_track_scores,
    load_track_tiers,
)

__all__ = [
    "download_tracks",
    "ensure_section_metrics",
    "extract_beats_for_track",
    "get_track_prediction",
    "load_annotations",
    "load_exportify_csvs",
    "load_track_features",
    "load_track_predictions",
    "load_track_scores",
    "load_track_tiers",
    "match_playlists",
    "print_status",
    "separate_and_analyze_track",
    "set_track_prediction",
    "set_track_predictions",
]


def main() -> None:
    from mapping_favourite_music_tracks.ingest import main as ingest_main

    ingest_main()
