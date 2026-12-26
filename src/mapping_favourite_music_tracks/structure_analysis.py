"""Music structure & chorus detection comparing pretrained All-In-One vs Audio+Lyrics Hybrid."""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf
from rapidfuzz import fuzz
from scipy.signal import find_peaks

from mapping_favourite_music_tracks.audio_analysis import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_STEMS_DIR,
    DEMUCS_SR,
    _decode_audio_mono,
    _decode_audio_stereo,
    _save_features_payload,
    get_stem_paths,
    load_track_features,
)
from mapping_favourite_music_tracks.viewer import (
    DEFAULT_ANNOTATIONS_PATH,
    load_annotations_raw,
)

ALLIN1_METHOD = "allin1_harmonix_all_v1"
ALLIN1_MODEL_NAME = "harmonix-all"
HYBRID_METHOD = "hybrid_audio_lyric_v2"
VOCAL_LYRICS_MODEL = "base.en"
VOCAL_LYRICS_VERSION = 2

VALID_LABELS = (
    "intro",
    "verse",
    "pre-chorus",
    "chorus",
    "post-chorus",
    "bridge",
    "inst",
    "break",
    "solo",
    "outro",
)

_ANALYSIS_SR = 22050
_WHISPER_SR = 16000
_STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")
_WHISPER_CACHE: dict[str, object] = {}


def _normalize_label(raw: str) -> str:
    label = str(raw or "").strip().lower().replace("_", "-")
    aliases = {
        "refrain": "chorus",
        "hook": "chorus",
        "instrumental": "inst",
        "prechorus": "pre-chorus",
        "postchorus": "post-chorus",
        "interlude": "inst",
        "silence": "break",
        "end": "outro",
        "start": "intro",
    }
    label = aliases.get(label, label)
    if label in VALID_LABELS:
        return label
    return "verse"


def _clean_text_tokens(text: str) -> list[str]:
    text = str(text or "").lower()
    text = re.sub(r"[’‘`]", "'", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [tok.strip("'") for tok in text.split() if tok.strip("'")]


def _clean_title_tokens(title: str) -> list[str]:
    t = str(title or "")
    t = re.sub(r"\([^)]*feat\.?[^)]*\)", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\([^)]*remaster[^)]*\)", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = re.sub(r"\s-\s.*$", " ", t)
    return _clean_text_tokens(t)


def _get_whisper_model(model_name: str = VOCAL_LYRICS_MODEL):
    model = _WHISPER_CACHE.get(model_name)
    if model is None:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _WHISPER_CACHE[model_name] = model
    return model


def _extract_vocal_lyrics(
    vocals_path: Path,
    model_name: str = VOCAL_LYRICS_MODEL,
    vocal_pitch: dict | None = None,
) -> dict[str, object]:
    """Transcribe isolated vocal stem without aggressive VAD, gating hallucinations with torchcrepe voicing."""
    audio_16k = _decode_audio_mono(vocals_path, sample_rate=_WHISPER_SR)
    if audio_16k.size < _WHISPER_SR:
        return {"model": model_name, "version": VOCAL_LYRICS_VERSION, "lines": [], "words": []}

    try:
        model = _get_whisper_model(model_name)
    except Exception:
        model_name = "tiny.en"
        model = _get_whisper_model(model_name)

    vp_midi = vocal_pitch.get("midi") if isinstance(vocal_pitch, dict) else None
    vp_hop = float((vocal_pitch or {}).get("hop_s") or 0.025) if isinstance(vocal_pitch, dict) else 0.025
    vp_arr = (
        np.array([float(x) if x is not None else np.nan for x in vp_midi], dtype=np.float64)
        if isinstance(vp_midi, list) and vp_midi
        else None
    )

    segs, _ = model.transcribe(
        audio_16k.astype(np.float32, copy=False),
        language="en",
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.55,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )

    _halluc_phrases = (
        "thank you for watching",
        "thanks for watching",
        "subscribe",
        "amara.org",
        "music",
        "subtitles by",
    )

    lines: list[dict[str, object]] = []
    words: list[list[object]] = []
    for seg in segs:
        text = str(seg.text or "").strip()
        if not text:
            continue
        low = text.lower()
        if any(p in low for p in _halluc_phrases) and len(text.split()) <= 6:
            continue
        st = float(seg.start)
        en = float(seg.end)
        # Reject segments over purely instrumental gaps using neural vocal pitch voicing
        if vp_arr is not None and vp_arr.size > 0 and en > st:
            i0 = max(0, int(round(st / vp_hop)))
            i1 = min(vp_arr.size, max(i0 + 1, int(round(en / vp_hop))))
            seg_vp = vp_arr[i0:i1]
            vf = float(np.sum(np.isfinite(seg_vp))) / max(1, seg_vp.size)
            if vf < 0.12:
                continue
        lines.append(
            {
                "start": round(st, 3),
                "end": round(en, 3),
                "text": text,
            }
        )
        if seg.words:
            for w in seg.words:
                wt = str(w.word or "").strip()
                if not wt:
                    continue
                prob = float(getattr(w, "probability", 0.0) or 0.0)
                if prob < 0.05 and len(wt) <= 2:
                    continue
                words.append([round(float(w.start), 3), round(float(w.end), 3), wt])

    return {"model": model_name, "version": VOCAL_LYRICS_VERSION, "lines": lines, "words": words}


def _words_from_lyrics(vocal_lyrics: dict[str, object]) -> list[tuple[float, float, str]]:
    raw_words = vocal_lyrics.get("words")
    if isinstance(raw_words, list) and raw_words:
        out: list[tuple[float, float, str]] = []
        for item in raw_words:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                out.append((float(item[0]), float(item[1]), str(item[2])))
        return out
    out = []
    for line in vocal_lyrics.get("lines") or []:
        if not isinstance(line, dict):
            continue
        st = float(line.get("start", 0.0))
        en = float(line.get("end", st))
        toks = str(line.get("text", "")).split()
        if not toks:
            continue
        step = max(0.0, en - st) / len(toks)
        for idx, tok in enumerate(toks):
            out.append((st + idx * step, st + (idx + 1) * step, tok))
    return out


def _postprocess_allin1_segments(
    raw_segments: list[object],
    duration_s: float,
    label_probs: np.ndarray | None,
    activation_fps: float | None,
    harmonix_labels: list[str],
) -> list[dict[str, object]]:
    """Strip degenerate start/end markers, absorb tiny edge slivers, and attach mean label confidence."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(harmonix_labels)}
    cleaned: list[dict[str, object]] = []
    for seg in raw_segments:
        raw_lbl = str(getattr(seg, "label", "")).strip().lower()
        st = max(0.0, min(duration_s, float(getattr(seg, "start", 0.0))))
        en = max(st, min(duration_s, float(getattr(seg, "end", st))))
        if raw_lbl in ("start", "end"):
            continue
        if en - st < 0.05:
            continue

        conf: float | None = None
        if (
            label_probs is not None
            and activation_fps
            and activation_fps > 0
            and raw_lbl in label_to_idx
            and label_probs.ndim == 2
        ):
            idx = label_to_idx[raw_lbl]
            f0 = max(0, int(round(st * activation_fps)))
            f1 = min(label_probs.shape[1], max(f0 + 1, int(round(en * activation_fps))))
            if f1 > f0:
                conf = round(float(np.mean(label_probs[idx, f0:f1])), 3)

        cleaned.append(
            {
                "start": round(st, 3),
                "end": round(en, 3),
                "label": _normalize_label(raw_lbl),
                "confidence": conf,
            }
        )

    if not cleaned:
        return [{"start": 0.0, "end": round(duration_s, 3), "label": "verse", "confidence": None}]

    # Absorb tiny edge slivers (< 1.5s) into adjacent segments
    while len(cleaned) > 1 and (cleaned[0]["end"] - cleaned[0]["start"]) < 1.5:
        cleaned.pop(0)
    while len(cleaned) > 1 and (cleaned[-1]["end"] - cleaned[-1]["start"]) < 1.5:
        cleaned.pop()

    # Snap boundaries to be contiguous and span [0.0, duration_s]
    cleaned[0]["start"] = 0.0
    cleaned[-1]["end"] = round(duration_s, 3)
    for i in range(len(cleaned) - 1):
        mid_or_next = round(float(cleaned[i + 1]["start"]), 3)
        if mid_or_next <= float(cleaned[i]["start"]):
            mid_or_next = float(cleaned[i]["end"])
        cleaned[i]["end"] = mid_or_next
        cleaned[i + 1]["start"] = mid_or_next

    # Merge adjacent segments that ended up with identical labels after normalization
    merged: list[dict[str, object]] = []
    for seg in cleaned:
        if merged and merged[-1]["label"] == seg["label"]:
            prev = merged[-1]
            d1 = float(prev["end"]) - float(prev["start"])
            d2 = float(seg["end"]) - float(seg["start"])
            prev["end"] = seg["end"]
            c1, c2 = prev.get("confidence"), seg.get("confidence")
            if c1 is not None and c2 is not None and (d1 + d2) > 0:
                prev["confidence"] = round((float(c1) * d1 + float(c2) * d2) / (d1 + d2), 3)
        else:
            merged.append(seg)

    return merged


def extract_structure_allin1_batch(
    track_items: list[tuple[str, float]],
    stems_dir: Path = DEFAULT_STEMS_DIR,
    model_name: str = ALLIN1_MODEL_NAME,
    device: str = "cpu",
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, dict[str, object]]:
    """Run pretrained allin1_infer on a batch of tracks reusing existing htdemucs_6s stems."""
    import allin1_infer as allin1
    from allin1_infer.config import HARMONIX_LABELS
    from allin1_infer.stems_input import StemsInput

    if not track_items:
        return {}

    report = progress_cb or (lambda _msg: None)
    results_map: dict[str, dict[str, object]] = {}

    with tempfile.TemporaryDirectory(prefix="mfmt_allin1_") as tmp_root:
        tmp_path = Path(tmp_root)
        stems_inputs: list[StemsInput] = []
        duration_map: dict[str, float] = {}

        for idx, (track_id, duration_s) in enumerate(track_items, start=1):
            report(f"[allin1] Preparing 4-stem WAVs {idx}/{len(track_items)}: {track_id}")
            stem_paths = get_stem_paths(track_id, stems_dir)
            out_dir = tmp_path / "wav_stems" / track_id
            out_dir.mkdir(parents=True, exist_ok=True)

            for sname in ("vocals", "drums", "bass"):
                arr = _decode_audio_stereo(stem_paths[sname], sample_rate=DEMUCS_SR)
                sf.write(out_dir / f"{sname}.wav", arr.T, DEMUCS_SR, subtype="PCM_16")

            other_acc: np.ndarray | None = None
            for sname in ("guitar", "piano", "other"):
                p = stem_paths.get(sname)
                if p and p.exists() and p.stat().st_size > 0:
                    arr = _decode_audio_stereo(p, sample_rate=DEMUCS_SR)
                    if other_acc is None:
                        other_acc = arr
                    else:
                        n = min(other_acc.shape[1], arr.shape[1])
                        other_acc = other_acc[:, :n] + arr[:, :n]
            if other_acc is None:
                raise FileNotFoundError(f"Missing other/guitar/piano stems for {track_id}")
            other_acc = np.clip(other_acc, -1.0, 1.0)
            sf.write(out_dir / "other.wav", other_acc.T, DEMUCS_SR, subtype="PCM_16")

            stems_inputs.append(
                StemsInput(
                    bass=out_dir / "bass.wav",
                    drums=out_dir / "drums.wav",
                    other=out_dir / "other.wav",
                    vocals=out_dir / "vocals.wav",
                    identifier=track_id,
                )
            )
            duration_map[track_id] = float(duration_s)

        report(f"[allin1] Running {model_name} inference on {len(stems_inputs)} tracks...")
        analysis_results = allin1.analyze(
            stems_input=stems_inputs,
            model=model_name,
            device=device,
            include_activations=True,
            demix_dir=tmp_path / "demix",
            spec_dir=tmp_path / "spec",
            keep_byproducts=False,
            multiprocess=False,
        )
        if not isinstance(analysis_results, list):
            analysis_results = [analysis_results]

        for res in analysis_results:
            tid = res.path.stem
            dur = duration_map.get(tid, float(res.segments[-1].end) if res.segments else 0.0)
            label_probs = res.activations.get("label") if isinstance(res.activations, dict) else None
            segments = _postprocess_allin1_segments(
                raw_segments=res.segments,
                duration_s=dur,
                label_probs=label_probs,
                activation_fps=res.activation_fps,
                harmonix_labels=list(HARMONIX_LABELS),
            )
            results_map[tid] = {
                "method": ALLIN1_METHOD,
                "model": model_name,
                "segments": segments,
            }

    return results_map


# ---------------------------------------------------------------------------
# Method 2: Independent Audio Structure + Vocal/Lyric Repetition Hybrid
# ---------------------------------------------------------------------------


def _build_bar_edges(downbeat_times: list[float], duration_s: float) -> np.ndarray:
    dbs = sorted(float(t) for t in (downbeat_times or []) if 0.0 <= float(t) < duration_s)
    if len(dbs) < 4:
        # Fallback to 2.0s pseudo-bars if downbeats are missing
        edges = list(np.arange(0.0, duration_s, 2.0))
        edges.append(duration_s)
        return np.asarray(edges, dtype=np.float64)

    diffs = np.diff(dbs)
    valid = diffs[(diffs >= 0.8) & (diffs <= 5.0)]
    bar_dur = float(np.median(valid)) if valid.size > 0 else 2.0

    # Prepend missing leading bars down to 0.0
    while dbs[0] > 0.65 * bar_dur:
        dbs.insert(0, max(0.0, dbs[0] - bar_dur))
    dbs[0] = 0.0

    # Append trailing bars up to duration_s
    while duration_s - dbs[-1] > 1.35 * bar_dur:
        dbs.append(dbs[-1] + bar_dur)
    if duration_s - dbs[-1] > 0.5 * bar_dur:
        dbs.append(duration_s)
    else:
        dbs[-1] = duration_s

    edges = np.asarray(dbs, dtype=np.float64)
    # Remove any degenerate tiny bars
    keep = [edges[0]]
    for t in edges[1:-1]:
        if t - keep[-1] >= 0.45 * bar_dur:
            keep.append(t)
    keep.append(duration_s)
    return np.asarray(keep, dtype=np.float64)


def _checkerboard_novelty(sim_matrix: np.ndarray, kernel_half: int) -> np.ndarray:
    n = sim_matrix.shape[0]
    nov = np.zeros(n, dtype=np.float64)
    if n < 2 * kernel_half + 1:
        return nov
    L = kernel_half
    grid = np.arange(-L, L)
    # Gaussian-tapered checkerboard kernel of shape (2L, 2L)
    k = np.ones((2 * L, 2 * L), dtype=np.float64)
    k[:L, L:] = -1.0
    k[L:, :L] = -1.0
    sigma = max(1.0, L / 2.2)
    gauss = np.exp(-0.5 * (grid[:, None] ** 2 + grid[None, :] ** 2) / (sigma**2))
    # Shift grid slightly so diagonal sits cleanly between indices L-1 and L
    g1 = np.exp(-0.5 * ((np.arange(2 * L) - (L - 0.5)) / sigma) ** 2)
    gauss = np.outer(g1, g1)
    kernel = k * gauss

    for b in range(L, n - L + 1):
        patch = sim_matrix[b - L : b + L, b - L : b + L]
        nov[b] = float(np.sum(patch * kernel))
    nov = np.maximum(0.0, nov)
    max_val = float(np.max(nov))
    if max_val > 1e-8:
        nov /= max_val
    return nov


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def _cosine_sim_matrix(mat: np.ndarray) -> np.ndarray:
    normed = _l2_normalize_rows(mat)
    return np.clip(normed @ normed.T, -1.0, 1.0)


def _zscore_cols(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=0, keepdims=True)
    sd = np.std(mat, axis=0, keepdims=True)
    return (mat - mu) / np.maximum(sd, 1e-6)


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    sd = float(np.std(arr))
    if sd < 1e-6:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / sd


def _bar_rms(sig: np.ndarray, bar_edges: np.ndarray, sr: int) -> np.ndarray:
    n_bars = len(bar_edges) - 1
    out = np.zeros(n_bars, dtype=np.float64)
    n_samp = sig.shape[0]
    for b in range(n_bars):
        i0 = max(0, min(n_samp, int(round(bar_edges[b] * sr))))
        i1 = max(i0 + 1, min(n_samp, int(round(bar_edges[b + 1] * sr))))
        seg = sig[i0:i1]
        if seg.size > 0:
            out[b] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
    return out


def _detect_boundaries(
    sim_total: np.ndarray,
    stem_profile_z: np.ndarray,
    mix_rms_z: np.ndarray,
    vocal_active: np.ndarray,
    bar_edges: np.ndarray,
) -> list[int]:
    """Return sorted bar boundary indices starting with 0 and ending with n_bars."""
    n_bars = len(bar_edges) - 1
    if n_bars <= 6:
        return [0, n_bars]

    nov4 = _checkerboard_novelty(sim_total, kernel_half=4)
    nov8 = _checkerboard_novelty(sim_total, kernel_half=8)
    nov_ssm = 0.55 * nov4 + 0.45 * nov8

    # Local arrangement/energy contrast across 4-bar windows
    contrast = np.zeros(n_bars + 1, dtype=np.float64)
    for b in range(2, n_bars - 1):
        w = min(4, b, n_bars - b)
        prev_prof = np.mean(stem_profile_z[b - w : b], axis=0)
        next_prof = np.mean(stem_profile_z[b : b + w], axis=0)
        prof_diff = float(np.linalg.norm(next_prof - prev_prof))
        e_diff = abs(float(np.mean(mix_rms_z[b : b + w]) - np.mean(mix_rms_z[b - w : b])))
        contrast[b] = prof_diff + 0.7 * e_diff
    c_max = float(np.max(contrast))
    if c_max > 1e-8:
        contrast /= c_max

    # Vocal activity transitions (instrumental <-> vocal)
    voc_trans = np.zeros(n_bars + 1, dtype=np.float64)
    for b in range(2, n_bars - 1):
        w = min(2, b, n_bars - b)
        voc_trans[b] = abs(float(np.mean(vocal_active[b : b + w]) - np.mean(vocal_active[b - w : b])))
    v_max = float(np.max(voc_trans))
    if v_max > 1e-8:
        voc_trans /= v_max

    # Combined novelty curve of length n_bars + 1 (index b is boundary before bar b)
    combined = np.zeros(n_bars + 1, dtype=np.float64)
    combined[:n_bars] = 0.55 * nov_ssm + 0.25 * contrast[:n_bars] + 0.20 * voc_trans[:n_bars]

    # Mild 4-bar phrase phase prior inferred from strong novelty peaks
    phase_scores = np.array([np.sum(combined[p::4] ** 2) for p in range(4)], dtype=np.float64)
    best_phase = int(np.argmax(phase_scores))
    prior = np.ones(n_bars + 1, dtype=np.float64)
    for b in range(n_bars + 1):
        if b % 4 == best_phase:
            prior[b] = 1.18
        elif b % 2 == best_phase % 2:
            prior[b] = 1.04
        else:
            prior[b] = 0.88
    score = combined * prior
    score[0] = 0.0
    score[n_bars] = 0.0

    # Peak picking with minimum spacing of 4 bars (slightly more sensitive prominence to catch verse/chorus drops)
    bar_dur = float(np.median(np.diff(bar_edges)))
    target_sections = max(7, min(15, int(round((bar_edges[-1] - bar_edges[0]) / 16.0))))
    peaks, _props = find_peaks(score, distance=4, prominence=0.045)

    # Also allow a sharp edge vocal-entry / vocal-exit boundary >= 2 bars from start/end
    chosen: list[int] = [0, n_bars]
    for p in peaks:
        if 4 <= p <= n_bars - 4:
            chosen.append(int(p))
    # Cap overly dense splits by keeping top-scoring peaks
    if len(chosen) - 1 > target_sections + 3:
        interior = sorted(chosen[1:-1], key=lambda idx: score[idx], reverse=True)
        interior = interior[: target_sections + 2]
        chosen = sorted([0, n_bars, *interior])

    chosen = sorted(set(chosen))

    # Detect short edge intro/outro transitions (2-3 bars) before first/after last vocal
    if chosen[1] >= 6:
        first_voc = next((b for b in range(n_bars) if vocal_active[b] >= 0.45), None)
        if first_voc is not None and 2 <= first_voc <= 4 and first_voc < chosen[1] - 2:
            chosen.append(first_voc)
    if chosen[-1] - chosen[-2] >= 6:
        last_voc = next((b for b in range(n_bars - 1, -1, -1) if vocal_active[b] >= 0.45), None)
        if last_voc is not None:
            outro_start = last_voc + 1
            if 2 <= (n_bars - outro_start) <= 4 and outro_start > chosen[-2] + 2:
                chosen.append(outro_start)
    chosen = sorted(set(chosen))

    # Recursively split overly long sections (>= 20 bars, or >= 16 bars if > 36s)
    changed = True
    while changed:
        changed = False
        new_chosen = [chosen[0]]
        for i in range(len(chosen) - 1):
            a, b = chosen[i], chosen[i + 1]
            sec_len = b - a
            sec_dur = float(bar_edges[b] - bar_edges[a])
            if sec_len >= 20 or (sec_len >= 16 and sec_dur >= 36.0):
                lo, hi = a + 4, b - 4
                if hi > lo:
                    best_split = lo + int(np.argmax(score[lo : hi + 1]))
                    if score[best_split] > 0.08 or sec_len >= 24:
                        new_chosen.append(best_split)
                        changed = True
            new_chosen.append(b)
        chosen = sorted(set(new_chosen))

    # Merge tiny interior slivers (< 3 bars unless clearly instrumental and >= 2 bars)
    while len(chosen) > 2:
        merged_any = False
        for i in range(len(chosen) - 1):
            a, b = chosen[i], chosen[i + 1]
            sec_len = b - a
            is_edge = i == 0 or i == len(chosen) - 2
            min_len = 2 if is_edge else 3
            if sec_len < min_len:
                if i == 0:
                    chosen.pop(1)
                elif i == len(chosen) - 2:
                    chosen.pop(-2)
                else:
                    # Drop the weaker boundary
                    if score[a] < score[b]:
                        chosen.pop(i)
                    else:
                        chosen.pop(i + 1)
                merged_any = True
                break
        if not merged_any:
            break

    # If a 2-bar edge is shorter than 3.0s and bar_dur is small, absorb it
    if len(chosen) > 2 and (bar_edges[chosen[1]] - bar_edges[chosen[0]]) < 2.8:
        chosen.pop(1)
    if len(chosen) > 2 and (bar_edges[chosen[-1]] - bar_edges[chosen[-2]]) < 2.8:
        chosen.pop(-2)

    # Also ensure if we have way too few sections (< 5) on a normal song, loosen threshold
    if len(chosen) - 1 < 5 and n_bars >= 24:
        extra_peaks, _ = find_peaks(score, distance=4, prominence=0.025)
        for p in sorted(extra_peaks, key=lambda idx: score[idx], reverse=True):
            if p < 4 or p > n_bars - 4:
                continue
            if all(abs(int(p) - c) >= 4 for c in chosen):
                chosen.append(int(p))
            if len(chosen) - 1 >= target_sections:
                break
        chosen = sorted(set(chosen))

    _ = bar_dur
    return chosen


def _resample_sequence(mat: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a (T, D) bar sequence to (target_len, D)."""
    T = mat.shape[0]
    if T == target_len:
        return mat
    if T == 1:
        return np.repeat(mat, target_len, axis=0)
    idx = np.linspace(0, T - 1, target_len)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(T - 1, lo + 1)
    frac = (idx - lo)[:, None]
    return mat[lo] * (1.0 - frac) + mat[hi] * frac


def _sequence_cosine_sim(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Lag-tolerant bar-sequence cosine similarity supporting 8-bar vs 16-bar repeats."""
    if seq_a.size == 0 or seq_b.size == 0:
        return 0.0
    a_n = _l2_normalize_rows(seq_a)
    b_n = _l2_normalize_rows(seq_b)
    # 1. Resampled global alignment
    target = max(4, min(a_n.shape[0], b_n.shape[0]))
    ar = _l2_normalize_rows(_resample_sequence(a_n, target))
    br = _l2_normalize_rows(_resample_sequence(b_n, target))
    best = float(np.mean(np.sum(ar * br, axis=1)))
    # 2. Sliding-window alignment (for double chorus matching single chorus)
    short, long = (a_n, b_n) if a_n.shape[0] <= b_n.shape[0] else (b_n, a_n)
    if long.shape[0] > short.shape[0]:
        s_len = short.shape[0]
        for off in range(long.shape[0] - s_len + 1):
            sim = float(np.mean(np.sum(short * long[off : off + s_len], axis=1)))
            if sim > best:
                best = sim
    # 3. Also test small circular/lag offset (±1 bar)
    for lag in (-1, 1):
        if abs(lag) < target:
            if lag > 0:
                sim = float(np.mean(np.sum(ar[lag:] * br[:-lag], axis=1)))
            else:
                sim = float(np.mean(np.sum(ar[:lag] * br[-lag:], axis=1)))
            if sim > best:
                best = sim
    return max(0.0, min(1.0, best))


def _lyric_similarity(tokens_a: list[str], tokens_b: list[str]) -> tuple[float, float]:
    """Return (blended_similarity, token_recall_of_shorter) guarding against shared single catchphrases."""
    if len(tokens_a) < 4 or len(tokens_b) < 4:
        return 0.0, 0.0

    str_a = " ".join(tokens_a)
    str_b = " ".join(tokens_b)
    ratio = float(fuzz.ratio(str_a, str_b)) / 100.0
    tsr = float(fuzz.token_set_ratio(str_a, str_b)) / 100.0

    bg_a = set(zip(tokens_a, tokens_a[1:]))
    bg_b = set(zip(tokens_b, tokens_b[1:]))
    bg_jacc = float(len(bg_a & bg_b)) / max(1, len(bg_a | bg_b))
    bg_cont = float(len(bg_a & bg_b)) / max(1, min(len(bg_a), len(bg_b)))

    tg_a = set(zip(tokens_a, tokens_a[1:], tokens_a[2:]))
    tg_b = set(zip(tokens_b, tokens_b[1:], tokens_b[2:]))
    tg_cont = float(len(tg_a & tg_b)) / max(1, min(len(tg_a), len(tg_b))) if (tg_a and tg_b) else 0.0

    ca, cb = Counter(tokens_a), Counter(tokens_b)
    shared = sum((ca & cb).values())
    recall_short = float(shared) / max(1, min(len(tokens_a), len(tokens_b)))

    blended = 0.25 * ratio + 0.20 * tsr + 0.25 * bg_jacc + 0.15 * bg_cont + 0.15 * tg_cont
    # Guard: if very few bigrams are shared and strings aren't globally similar, damp token_set_ratio inflation
    if len(bg_a & bg_b) < 2 and ratio < 0.45:
        blended *= 0.55
    return min(1.0, max(0.0, blended)), min(1.0, max(0.0, recall_short))


def _title_match_score(title_tokens: list[str], sec_tokens: list[str]) -> float:
    if not title_tokens or not sec_tokens:
        return 0.0
    title_str = " ".join(title_tokens)
    sec_str = " ".join(sec_tokens)
    pr = float(fuzz.partial_ratio(title_str, sec_str)) / 100.0
    tset = set(title_tokens)
    sset = set(sec_tokens)
    tok_recall = float(len(tset & sset)) / max(1, len(tset))
    exact_phrase = 1.0 if (len(title_tokens) >= 2 and title_str in sec_str) else 0.0
    # Guard against single-word titles giving noisy high partial_ratio
    if len(title_tokens) == 1:
        return 0.8 * tok_recall + 0.2 * pr
    return min(1.0, 0.45 * tok_recall + 0.35 * pr + 0.20 * exact_phrase)


def extract_structure_hybrid(
    track_id: str,
    features: dict,
    track_name: str = "",
    stems_dir: Path = DEFAULT_STEMS_DIR,
    vocal_lyrics: dict[str, object] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run independent Audio Structure + Vocal/Lyric Repetition Hybrid detector.

    Returns (hybrid_structure_dict, vocal_lyrics_dict).
    """
    report = progress_cb or (lambda _msg: None)
    stem_paths = get_stem_paths(track_id, stems_dir)
    duration_s = float(features.get("duration_s") or 0.0)

    if vocal_lyrics is None or vocal_lyrics.get("version") != VOCAL_LYRICS_VERSION:
        report(f"[hybrid] Transcribing isolated vocals with Whisper ({VOCAL_LYRICS_MODEL}, vad=off+crepe_gate): {track_id}")
        vocal_lyrics = _extract_vocal_lyrics(
            stem_paths["vocals"],
            model_name=VOCAL_LYRICS_MODEL,
            vocal_pitch=features.get("vocal_pitch") if isinstance(features.get("vocal_pitch"), dict) else None,
        )

    words = _words_from_lyrics(vocal_lyrics)

    # Load stems at 22050 Hz mono
    stem_mono: dict[str, np.ndarray] = {}
    for sname in _STEM_ORDER:
        p = stem_paths.get(sname)
        if p and p.exists() and p.stat().st_size > 0:
            stem_mono[sname] = _decode_audio_mono(p, sample_rate=_ANALYSIS_SR)
    if not stem_mono:
        raise FileNotFoundError(f"No stems found for {track_id}")

    min_len = min(arr.shape[0] for arr in stem_mono.values())
    if duration_s <= 0:
        duration_s = min_len / float(_ANALYSIS_SR)

    mix_mono = np.zeros(min_len, dtype=np.float32)
    harm_mono = np.zeros(min_len, dtype=np.float32)
    for sname, arr in stem_mono.items():
        seg = arr[:min_len]
        mix_mono += seg
        if sname not in ("vocals", "drums"):
            harm_mono += seg

    beats_obj = features.get("beats") if isinstance(features.get("beats"), dict) else {}
    downbeats = list(beats_obj.get("downbeat_times") or [])
    bar_edges = _build_bar_edges(downbeats, duration_s)
    n_bars = len(bar_edges) - 1

    # Frame-level chroma (harmonic non-drum mix) and MFCC (full mix)
    hop_len = 512
    chroma_frames = librosa.feature.chroma_cqt(y=harm_mono, sr=_ANALYSIS_SR, hop_length=hop_len, n_chroma=12)
    mfcc_frames = librosa.feature.mfcc(y=mix_mono, sr=_ANALYSIS_SR, hop_length=hop_len, n_mfcc=13)[1:, :]
    frame_times = librosa.frames_to_time(np.arange(chroma_frames.shape[1]), sr=_ANALYSIS_SR, hop_length=hop_len)

    bar_chroma = np.zeros((n_bars, 12), dtype=np.float64)
    bar_mfcc = np.zeros((n_bars, 12), dtype=np.float64)
    for b in range(n_bars):
        t0, t1 = bar_edges[b], bar_edges[b + 1]
        mask = (frame_times >= t0) & (frame_times < t1)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(frame_times - 0.5 * (t0 + t1))))
            bar_chroma[b] = chroma_frames[:, nearest]
            bar_mfcc[b] = mfcc_frames[:, nearest]
        else:
            bar_chroma[b] = np.median(chroma_frames[:, mask], axis=1)
            bar_mfcc[b] = np.mean(mfcc_frames[:, mask], axis=1)

    bar_chroma_n = _l2_normalize_rows(bar_chroma)
    bar_mfcc_z = _zscore_cols(bar_mfcc)

    # Stem RMS profiles per bar
    stem_rms = np.zeros((n_bars, len(_STEM_ORDER)), dtype=np.float64)
    for si, sname in enumerate(_STEM_ORDER):
        if sname in stem_mono:
            stem_rms[:, si] = _bar_rms(stem_mono[sname][:min_len], bar_edges, _ANALYSIS_SR)
    total_rms = np.maximum(np.sum(stem_rms, axis=1, keepdims=True), 1e-6)
    stem_log_rel = np.log(np.maximum(stem_rms / total_rms, 1e-4))
    stem_profile_z = _zscore_cols(stem_log_rel)

    mix_rms = _bar_rms(mix_mono, bar_edges, _ANALYSIS_SR)
    drum_rms = stem_rms[:, _STEM_ORDER.index("drums")]
    vocal_rms = stem_rms[:, _STEM_ORDER.index("vocals")]
    mix_rms_z = _zscore_1d(np.log(np.maximum(mix_rms, 1e-5)))
    drum_rms_z = _zscore_1d(np.log(np.maximum(drum_rms, 1e-5)))

    # Vocal pitch & voiced fraction from cached torchcrepe features
    vp = features.get("vocal_pitch") if isinstance(features.get("vocal_pitch"), dict) else {}
    vp_midi = vp.get("midi") if isinstance(vp.get("midi"), list) else []
    vp_hop = float(vp.get("hop_s") or 0.025)
    vp_arr = np.array([float(x) if x is not None else np.nan for x in vp_midi], dtype=np.float64)
    valid_midi = vp_arr[np.isfinite(vp_arr)]
    track_median_midi = float(np.median(valid_midi)) if valid_midi.size > 0 else np.nan

    bar_voiced_frac = np.zeros(n_bars, dtype=np.float64)
    bar_word_cov = np.zeros(n_bars, dtype=np.float64)
    bar_word_count = np.zeros(n_bars, dtype=np.int32)
    bar_midi_lift = np.full(n_bars, np.nan, dtype=np.float64)

    for b in range(n_bars):
        t0, t1 = bar_edges[b], bar_edges[b + 1]
        dur = max(0.05, t1 - t0)
        if vp_arr.size > 0:
            i0 = max(0, int(round(t0 / vp_hop)))
            i1 = min(vp_arr.size, max(i0 + 1, int(round(t1 / vp_hop))))
            seg_m = vp_arr[i0:i1]
            fin = seg_m[np.isfinite(seg_m)]
            bar_voiced_frac[b] = float(fin.size) / max(1, seg_m.size)
            if fin.size >= 5 and math.isfinite(track_median_midi):
                bar_midi_lift[b] = float(np.median(fin)) - track_median_midi

        cov = 0.0
        wc = 0
        for ws, we, _wt in words:
            if we <= t0:
                continue
            if ws >= t1:
                break
            ov = min(t1, we) - max(t0, ws)
            if ov > 0:
                cov += ov
            if t0 <= 0.5 * (ws + we) < t1:
                wc += 1
        bar_word_cov[b] = min(1.0, cov / dur)
        bar_word_count[b] = wc

    vocal_active = np.clip(0.55 * bar_voiced_frac + 0.45 * np.minimum(1.0, bar_word_cov * 1.4), 0.0, 1.0)

    # Bar-level self-similarity matrices
    sim_harm = _cosine_sim_matrix(bar_chroma_n)
    bar_timb = np.hstack([bar_mfcc_z, 0.85 * stem_profile_z])
    sim_timb = _cosine_sim_matrix(bar_timb)
    sim_total = 0.55 * sim_harm + 0.45 * sim_timb

    # Boundary detection
    bounds = _detect_boundaries(sim_total, stem_profile_z, mix_rms_z, vocal_active, bar_edges)

    # Build raw section descriptors
    sections: list[dict[str, object]] = []
    for i in range(len(bounds) - 1):
        b0, b1 = bounds[i], bounds[i + 1]
        t0, t1 = float(bar_edges[b0]), float(bar_edges[b1])
        sec_words = [wt for ws, we, wt in words if t0 <= 0.5 * (ws + we) < t1]
        sec_text = " ".join(sec_words).strip()
        sec_tokens = _clean_text_tokens(sec_text)
        lifts = bar_midi_lift[b0:b1]
        fin_lifts = lifts[np.isfinite(lifts)]
        sections.append(
            {
                "idx": i,
                "b0": b0,
                "b1": b1,
                "n_bars": b1 - b0,
                "start": round(t0, 3),
                "end": round(t1, 3),
                "words_raw": sec_words,
                "tokens": sec_tokens,
                "lyric_snippet": " ".join(sec_words[:8]).strip(),
                "word_count": len(sec_tokens),
                "voiced_frac": float(np.mean(bar_voiced_frac[b0:b1])),
                "vocal_active": float(np.mean(vocal_active[b0:b1])),
                "mix_rms_z": float(np.mean(mix_rms_z[b0:b1])),
                "drum_rms_z": float(np.mean(drum_rms_z[b0:b1])),
                "vocal_rms_mean": float(np.mean(vocal_rms[b0:b1])),
                "vocal_lift_st": float(np.median(fin_lifts)) if fin_lifts.size > 0 else 0.0,
                "label": "verse",
                "cluster": -1,
                "lyric_repeat_score": 0.0,
                "confidence": 0.5,
            }
        )

    n_sec = len(sections)
    if n_sec == 0:
        return (
            {
                "method": HYBRID_METHOD,
                "segments": [{"start": 0.0, "end": round(duration_s, 3), "label": "verse", "confidence": 0.3}],
            },
            vocal_lyrics,
        )

    # Pairwise audio & lyric similarity matrices
    A_mat = np.zeros((n_sec, n_sec), dtype=np.float64)
    L_mat = np.zeros((n_sec, n_sec), dtype=np.float64)
    R_mat = np.zeros((n_sec, n_sec), dtype=np.float64)  # shorter-section token recall
    for i in range(n_sec):
        A_mat[i, i] = 1.0
        L_mat[i, i] = 1.0
        R_mat[i, i] = 1.0
        bi0, bi1 = int(sections[i]["b0"]), int(sections[i]["b1"])
        for j in range(i + 1, n_sec):
            bj0, bj1 = int(sections[j]["b0"]), int(sections[j]["b1"])
            h_sim = _sequence_cosine_sim(bar_chroma_n[bi0:bi1], bar_chroma_n[bj0:bj1])
            t_sim = _sequence_cosine_sim(bar_timb[bi0:bi1], bar_timb[bj0:bj1])
            a_sim = 0.55 * h_sim + 0.45 * t_sim
            l_sim, rec = _lyric_similarity(sections[i]["tokens"], sections[j]["tokens"])
            A_mat[i, j] = A_mat[j, i] = a_sim
            L_mat[i, j] = L_mat[j, i] = l_sim
            R_mat[i, j] = R_mat[j, i] = rec

    # Title match per section
    title_tokens = _clean_title_tokens(track_name)
    title_scores = [_title_match_score(title_tokens, s["tokens"]) for s in sections]

    # Stage 1: Intro, Outro, and Interior Instrumental sections
    voc_indices: list[int] = []
    for i, s in enumerate(sections):
        is_low_vocal = (float(s["voiced_frac"]) < 0.22 and int(s["word_count"]) < 5) or (
            float(s["vocal_active"]) < 0.20 and int(s["word_count"]) < 6
        )
        if i == 0 and (is_low_vocal or (int(s["word_count"]) <= 6 and float(s["mix_rms_z"]) < -0.35)):
            s["label"] = "intro"
            s["confidence"] = round(min(0.95, 0.65 + (0.30 if is_low_vocal else 0.12)), 3)
        elif i == n_sec - 1 and (
            is_low_vocal
            or (float(s["mix_rms_z"]) < -0.65 and max((L_mat[i, j] for j in range(n_sec - 1)), default=0.0) < 0.42)
        ):
            s["label"] = "outro"
            s["confidence"] = round(min(0.95, 0.65 + (0.28 if is_low_vocal else 0.10)), 3)
        elif is_low_vocal:
            s["label"] = "inst"
            s["confidence"] = round(min(0.90, 0.58 + 0.30 * (1.0 - float(s["vocal_active"]))), 3)
        else:
            voc_indices.append(i)

    # Also treat a trailing very quiet instrumental section following an outro? No, only last is outro.
    if not voc_indices:
        voc_indices = list(range(n_sec))

    # Stage 2: Non-chaining average-linkage clustering on combined lyric + audio similarity
    # (prevents transitive union-find from chaining verses into the chorus cluster)
    def pair_compatible(i: int, j: int) -> tuple[bool, float]:
        li, ai = L_mat[i, j], A_mat[i, j]
        wc_i, wc_j = int(sections[i]["word_count"]), int(sections[j]["word_count"])
        both_dense = wc_i >= 10 and wc_j >= 10
        if wc_i >= 4 and wc_j >= 4:
            comb = 0.62 * li + 0.38 * ai
        else:
            comb = ai
        same_lyrics = li >= 0.42
        strong_combined = (wc_i >= 4 and wc_j >= 4 and comb >= 0.50 and li >= 0.28)
        # Never link two dense sections with clearly unrelated lyrics on audio alone
        audio_only = (ai >= 0.74) and (not both_dense or li >= 0.22)
        return (same_lyrics or strong_combined or audio_only), comb

    aff_sum = {
        i: sum(pair_compatible(i, j)[1] for j in voc_indices if j != i and pair_compatible(i, j)[0])
        for i in voc_indices
    }
    seed_order = sorted(voc_indices, key=lambda i: (aff_sum[i], float(sections[i]["lyric_repeat_score"])), reverse=True)
    assigned: set[int] = set()
    clusters: list[list[int]] = []
    for seed in seed_order:
        if seed in assigned:
            continue
        group = [seed]
        assigned.add(seed)
        cands = sorted(
            [j for j in voc_indices if j not in assigned],
            key=lambda j: pair_compatible(seed, j)[1],
            reverse=True,
        )
        for j in cands:
            ok_seed, _ = pair_compatible(seed, j)
            if not ok_seed:
                continue
            # Require compatibility with the majority (average linkage) of existing members
            compat_vals = [pair_compatible(m, j) for m in group]
            ok_frac = sum(1 for ok, _ in compat_vals if ok) / max(1, len(group))
            mean_l_grp = float(np.mean([L_mat[m, j] for m in group]))
            mean_a_grp = float(np.mean([A_mat[m, j] for m in group]))
            wc_j = int(sections[j]["word_count"])
            if ok_frac >= 0.65 and (mean_l_grp >= 0.30 or (wc_j < 8 and mean_a_grp >= 0.70)):
                group.append(j)
                assigned.add(j)
        clusters.append(sorted(group))

    # Assign stable cluster IDs ordered by first appearance
    clusters.sort(key=lambda c: c[0])
    for cid, members in enumerate(clusters):
        for m in members:
            sections[m]["cluster"] = cid

    # Per-section lyric repeat score (best lyric similarity to any OTHER vocal section)
    for i in voc_indices:
        others = [L_mat[i, j] for j in voc_indices if j != i]
        sections[i]["lyric_repeat_score"] = round(float(max(others)) if others else 0.0, 3)

    # Compute vocal-section-relative acoustic lift z-scores
    voc_mix_vals = np.array([float(sections[i]["mix_rms_z"]) for i in voc_indices], dtype=np.float64)
    voc_drum_vals = np.array([float(sections[i]["drum_rms_z"]) for i in voc_indices], dtype=np.float64)
    voc_lift_vals = np.array([float(sections[i]["vocal_lift_st"]) for i in voc_indices], dtype=np.float64)
    rel_mix = _zscore_1d(voc_mix_vals)
    rel_drum = _zscore_1d(voc_drum_vals)
    rel_lift = _zscore_1d(voc_lift_vals)
    voc_pos = {i: k for k, i in enumerate(voc_indices)}

    def section_energy_score(i: int) -> float:
        k = voc_pos[i]
        return float(0.45 * rel_mix[k] + 0.30 * rel_drum[k] + 0.25 * max(-1.5, min(2.0, rel_lift[k])))

    # Stage 3: Select the Chorus cluster
    best_cid = -1
    best_score = -1e9
    for cid, members in enumerate(clusters):
        if len(members) >= 2:
            pair_l = [L_mat[members[a], members[b]] for a in range(len(members)) for b in range(a + 1, len(members))]
            pair_a = [A_mat[members[a], members[b]] for a in range(len(members)) for b in range(a + 1, len(members))]
            mean_l = float(np.mean(pair_l))
            mean_a = float(np.mean(pair_a))
        else:
            mean_l = 0.0
            mean_a = 0.0

        t_match = float(max(title_scores[m] for m in members))
        t_mean = float(np.mean([title_scores[m] for m in members]))
        e_score = float(np.mean([section_energy_score(m) for m in members]))

        # Reward 2-4 occurrences spanning across first and second halves of the song
        occ_bonus = 0.0
        if len(members) == 2:
            occ_bonus = 0.35
        elif len(members) in (3, 4):
            occ_bonus = 0.65
        elif len(members) >= 5:
            occ_bonus = 0.50

        centers = [(float(sections[m]["start"]) + float(sections[m]["end"])) * 0.5 / max(1.0, duration_s) for m in members]
        span_bonus = 0.25 if (max(centers) - min(centers) >= 0.35) else 0.0

        # Slight penalty for very short repeated fragments (< 3.5 bars) unless they strongly contain title
        avg_bars = float(np.mean([int(sections[m]["n_bars"]) for m in members]))
        short_pen = -0.35 if (avg_bars < 3.5 and t_match < 0.7) else 0.0

        # Favor clusters that don't start right at bar 0 unless repeated with high energy
        intro_pen = -0.20 if (0 in members and e_score < 0.3 and t_match < 0.65) else 0.0

        # When a song has paired repeated pre-chorus + chorus, the chorus is typically the one
        # containing the title more strongly, slightly higher energy, and appearing right after the other
        later_in_pair_bonus = 0.0
        for other_cid, other_members in enumerate(clusters):
            if other_cid == cid or len(other_members) < 2 or len(members) < 2:
                continue
            follows_count = sum(1 for m in members if (m - 1) in other_members)
            if follows_count >= 2:
                later_in_pair_bonus = 0.22
                break

        total_score = (
            1.40 * mean_l
            + 0.40 * mean_a
            + 1.05 * t_match
            + 0.45 * t_mean
            + 0.55 * e_score
            + occ_bonus
            + span_bonus
            + later_in_pair_bonus
            + short_pen
            + intro_pen
        )
        if total_score > best_score:
            best_score = total_score
            best_cid = cid

    chorus_set: set[int] = set(clusters[best_cid]) if best_cid >= 0 else set()

    # Rescue any key-changed/stripped/partial chorus whose lyrics strongly match the winning chorus
    if chorus_set:
        for i in voc_indices:
            if i in chorus_set:
                continue
            max_l = max(L_mat[i, c] for c in chorus_set)
            max_r = max(R_mat[i, c] for c in chorus_set)
            if max_l >= 0.42 or (max_r >= 0.65 and title_scores[i] >= 0.60 and max_l >= 0.25):
                chorus_set.add(i)

    # Also drop a weak member from chorus_set if it got pulled in only by chaining with low lyric & energy match
    if len(chorus_set) >= 3:
        core = sorted(chorus_set)
        to_remove = []
        for i in core:
            others = [c for c in core if c != i]
            if max(L_mat[i, c] for c in others) < 0.28 and title_scores[i] < 0.45 and section_energy_score(i) < -0.5:
                to_remove.append(i)
        for i in to_remove:
            chorus_set.remove(i)

    for i in chorus_set:
        sections[i]["label"] = "chorus"
        others = [c for c in chorus_set if c != i]
        rep_l = max((L_mat[i, c] for c in others), default=0.0)
        rep_a = max((A_mat[i, c] for c in others), default=0.0)
        conf = 0.48 + 0.25 * rep_l + 0.12 * title_scores[i] + 0.10 * rep_a + 0.05 * max(0.0, section_energy_score(i))
        sections[i]["confidence"] = round(min(0.97, max(0.35, conf)), 3)

    # Stage 4: Refine pre-chorus, post-chorus, bridge, and verse
    chorus_sorted = sorted(chorus_set)
    first_chorus = chorus_sorted[0] if chorus_sorted else n_sec
    second_chorus = chorus_sorted[1] if len(chorus_sorted) >= 2 else n_sec
    last_chorus = chorus_sorted[-1] if chorus_sorted else -1

    # Detect pre-chorus: short vocal section immediately preceding 2+ choruses that repeats
    pre_candidates = [
        c - 1
        for c in chorus_sorted
        if c - 1 >= 0 and c - 1 not in chorus_set and sections[c - 1]["label"] not in ("intro", "inst", "outro")
    ]
    pre_set: set[int] = set()
    for a_i in range(len(pre_candidates)):
        i = pre_candidates[a_i]
        if int(sections[i]["n_bars"]) > 8 or (float(sections[i]["end"]) - float(sections[i]["start"])) > 20.0:
            continue
        for b_i in range(a_i + 1, len(pre_candidates)):
            j = pre_candidates[b_i]
            if int(sections[j]["n_bars"]) > 8 or (float(sections[j]["end"]) - float(sections[j]["start"])) > 20.0:
                continue
            if L_mat[i, j] >= 0.38 or A_mat[i, j] >= 0.65:
                pre_set.add(i)
                pre_set.add(j)

    # Detect post-chorus: short vocal section immediately following 2+ choruses that repeats
    post_candidates = [
        c + 1
        for c in chorus_sorted
        if c + 1 < n_sec
        and c + 1 not in chorus_set
        and c + 1 not in pre_set
        and sections[c + 1]["label"] not in ("intro", "inst", "outro")
    ]
    post_set: set[int] = set()
    for a_i in range(len(post_candidates)):
        i = post_candidates[a_i]
        if int(sections[i]["n_bars"]) > 8 or (float(sections[i]["end"]) - float(sections[i]["start"])) > 18.0:
            continue
        for b_i in range(a_i + 1, len(post_candidates)):
            j = post_candidates[b_i]
            if int(sections[j]["n_bars"]) > 8 or (float(sections[j]["end"]) - float(sections[j]["start"])) > 18.0:
                continue
            if L_mat[i, j] >= 0.38 or A_mat[i, j] >= 0.65:
                post_set.add(i)
                post_set.add(j)

    for i in pre_set:
        sections[i]["label"] = "pre-chorus"
        sections[i]["confidence"] = round(min(0.85, 0.55 + 0.25 * float(sections[i]["lyric_repeat_score"])), 3)
    for i in post_set:
        sections[i]["label"] = "post-chorus"
        sections[i]["confidence"] = round(min(0.85, 0.55 + 0.25 * float(sections[i]["lyric_repeat_score"])), 3)

    # Remaining vocal sections: verse vs bridge
    remaining = [
        i
        for i in voc_indices
        if i not in chorus_set and i not in pre_set and i not in post_set and sections[i]["label"] not in ("intro", "outro", "inst")
    ]
    first_verse = next((i for i in remaining if i < first_chorus), remaining[0] if remaining else None)

    for i in remaining:
        center_frac = 0.5 * (float(sections[i]["start"]) + float(sections[i]["end"])) / max(1.0, duration_s)
        sim_to_v1 = A_mat[i, first_verse] if (first_verse is not None and i != first_verse) else 0.0
        lyr_to_v1 = L_mat[i, first_verse] if (first_verse is not None and i != first_verse) else 0.0
        lyr_to_ch = max((L_mat[i, c] for c in chorus_sorted), default=0.0)
        is_late = (i > second_chorus or center_frac >= 0.55) and (i < last_chorus or last_chorus == -1)
        is_unique = sim_to_v1 < 0.66 and lyr_to_v1 < 0.35 and lyr_to_ch < 0.35
        if is_late and is_unique and len(chorus_sorted) >= 2:
            sections[i]["label"] = "bridge"
            sections[i]["confidence"] = round(min(0.82, 0.52 + 0.25 * (1.0 - sim_to_v1)), 3)
        else:
            sections[i]["label"] = "verse"
            sections[i]["confidence"] = round(min(0.88, 0.55 + 0.20 * (1.0 - lyr_to_ch)), 3)

    # Output clean contiguous segments; merge adjacent identical labels (e.g. double chorus)
    out_segments: list[dict[str, object]] = []
    for s in sections:
        seg_obj: dict[str, object] = {
            "start": float(s["start"]),
            "end": float(s["end"]),
            "label": str(s["label"]),
            "confidence": float(s["confidence"]),
            "lyric_snippet": str(s["lyric_snippet"]),
            "lyric_repeat_score": float(s["lyric_repeat_score"]),
            "energy_z": round(float(s["mix_rms_z"]), 2),
            "audio_cluster": int(s["cluster"]),
        }
        if out_segments and out_segments[-1]["label"] == seg_obj["label"]:
            prev = out_segments[-1]
            d1 = float(prev["end"]) - float(prev["start"])
            d2 = float(seg_obj["end"]) - float(seg_obj["start"])
            prev["end"] = seg_obj["end"]
            if d1 + d2 > 0:
                prev["confidence"] = round((float(prev["confidence"]) * d1 + float(seg_obj["confidence"]) * d2) / (d1 + d2), 3)
                prev["energy_z"] = round((float(prev["energy_z"]) * d1 + float(seg_obj["energy_z"]) * d2) / (d1 + d2), 2)
            prev["lyric_repeat_score"] = max(float(prev["lyric_repeat_score"]), float(seg_obj["lyric_repeat_score"]))
            if not prev["lyric_snippet"] and seg_obj["lyric_snippet"]:
                prev["lyric_snippet"] = seg_obj["lyric_snippet"]
        else:
            out_segments.append(seg_obj)

    if out_segments:
        out_segments[0]["start"] = 0.0
        out_segments[-1]["end"] = round(duration_s, 3)

    return {"method": HYBRID_METHOD, "segments": out_segments}, vocal_lyrics


# ---------------------------------------------------------------------------
# Comparison & Self-Verification Metrics
# ---------------------------------------------------------------------------


def _frame_label_mask(segments: list[dict], duration_s: float, label: str = "chorus", dt: float = 0.1) -> np.ndarray:
    n = max(1, int(math.ceil(duration_s / dt)))
    mask = np.zeros(n, dtype=bool)
    for seg in segments:
        if str(seg.get("label", "")).lower() != label:
            continue
        i0 = max(0, int(round(float(seg["start"]) / dt)))
        i1 = min(n, int(round(float(seg["end"]) / dt)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


def _mask_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(pred & ref))
    fp = int(np.sum(pred & ~ref))
    fn = int(np.sum(~pred & ref))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}


def _boundary_f1(segs_a: list[dict], segs_b: list[dict], tol_s: float = 3.0) -> float:
    ba = [float(s["start"]) for s in segs_a[1:]]
    bb = [float(s["start"]) for s in segs_b[1:]]
    if not ba and not bb:
        return 1.0
    if not ba or not bb:
        return 0.0
    used_b: set[int] = set()
    hits = 0
    for ta in ba:
        best_j = None
        best_d = tol_s + 1e-9
        for j, tb in enumerate(bb):
            if j in used_b:
                continue
            d = abs(ta - tb)
            if d <= tol_s and d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            used_b.add(best_j)
            hits += 1
    prec = hits / len(ba)
    rec = hits / len(bb)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _print_comparison_report(
    track_rows: list[dict[str, object]],
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> None:
    print(f"\n{'Tier':<4} {'Track':<28} {'M1#':>3} {'M2#':>3} {'M1Ch':>4} {'M2Ch':>4} {'ChIoU':>6} {'ChF1':>6} {'BndF1':>6}")
    print("-" * 74)
    ious, f1s, bf1s = [], [], []
    for row in track_rows:
        tid = str(row["track_id"])
        feat = load_track_features(tid, features_dir) or {}
        dur = float(feat.get("duration_s") or 0.0)
        struct = feat.get("structure") or {}
        s1 = (struct.get("allin1") or {}).get("segments") or []
        s2 = (struct.get("hybrid") or {}).get("segments") or []
        m1 = _frame_label_mask(s1, dur, "chorus")
        m2 = _frame_label_mask(s2, dur, "chorus")
        mm = _mask_metrics(m1, m2)
        bf1 = _boundary_f1(s1, s2, tol_s=3.0)
        c1 = sum(1 for s in s1 if s.get("label") == "chorus")
        c2 = sum(1 for s in s2 if s.get("label") == "chorus")
        ious.append(mm["iou"])
        f1s.append(mm["f1"])
        bf1s.append(bf1)
        name = str(row["track_name"])[:27]
        print(
            f"{row['tier']:<4} {name:<28} {len(s1):>3} {len(s2):>3} {c1:>4} {c2:>4} "
            f"{mm['iou']:>6.2f} {mm['f1']:>6.2f} {bf1:>6.2f}"
        )
    if ious:
        print("-" * 74)
        print(
            f"{'AVG':<4} {'(' + str(len(ious)) + ' tracks)':<28} {'':>3} {'':>3} {'':>4} {'':>4} "
            f"{np.mean(ious):>6.2f} {np.mean(f1s):>6.2f} {np.mean(bf1s):>6.2f}"
        )


def _select_tracks(
    playlist: str | None,
    tiers: set[str] | None,
    track_ids: list[str] | None,
    annotations_path: Path = DEFAULT_ANNOTATIONS_PATH,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> list[dict[str, object]]:
    raw = load_annotations_raw(annotations_path)
    tracks_dict = raw.get("tracks") or {}
    out: list[dict[str, object]] = []
    wanted_ids = set(track_ids) if track_ids else None
    for tid, entry in tracks_dict.items():
        if not isinstance(entry, dict):
            continue
        if wanted_ids is not None and tid not in wanted_ids:
            continue
        pls = [p.strip() for p in re.split(r"[,|]", str(entry.get("playlists", ""))) if p.strip()]
        tier = str(entry.get("tier") or "").strip().upper()
        if playlist and playlist not in pls:
            continue
        if tiers and tier not in tiers:
            continue
        feat_path = features_dir / f"{tid}.json"
        if not feat_path.exists():
            continue
        out.append(
            {
                "track_id": tid,
                "track_name": str(entry.get("track_name", "")),
                "artist_names": str(entry.get("artist_names", "")),
                "tier": tier,
            }
        )
    tier_order = {"S": 0, "A": 1, "B": 2, "C": 3, "D": 4, "F": 5}
    out.sort(key=lambda r: (tier_order.get(str(r["tier"]), 9), str(r["track_name"])))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="extract-structure",
        description="Extract song structure & chorus segments via allin1 (Method 1) and Audio+Lyrics Hybrid (Method 2).",
    )
    parser.add_argument("--playlist", default=None, help="Filter to a playlist name (e.g. polo).")
    parser.add_argument("--tiers", default=None, help="Comma-separated tier filter (e.g. S,A).")
    parser.add_argument("--track-id", dest="track_ids", action="append", default=None, help="Specific track ID(s).")
    parser.add_argument("--methods", default="allin1,hybrid", help="Comma-separated methods: allin1,hybrid.")
    parser.add_argument("--model", default=ALLIN1_MODEL_NAME, help=f"allin1 model name (default: {ALLIN1_MODEL_NAME}).")
    parser.add_argument("--device", default="cpu", help="Inference device for allin1 (default: cpu).")
    parser.add_argument("--force", action="store_true", help="Recompute even if already cached.")
    parser.add_argument("--report", action="store_true", help="Print comparison report.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--stems-dir", type=Path, default=DEFAULT_STEMS_DIR)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    args = parser.parse_args(argv)

    tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()} if args.tiers else None
    methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
    rows = _select_tracks(args.playlist, tiers, args.track_ids, args.annotations, args.features_dir)
    if not rows:
        print("No matching tracks found.")
        return

    print(f"Selected {len(rows)} tracks (methods: {', '.join(sorted(methods))}).")

    def log(msg: str) -> None:
        print(msg, flush=True)

    # Batch Method 1: allin1_infer (loads 8-fold ensemble only once!)
    if "allin1" in methods:
        todo_m1: list[tuple[str, float]] = []
        for r in rows:
            tid = str(r["track_id"])
            feat = load_track_features(tid, args.features_dir) or {}
            struct = feat.get("structure") if isinstance(feat.get("structure"), dict) else {}
            existing_m1 = struct.get("allin1") if isinstance(struct.get("allin1"), dict) else None
            if not args.force and existing_m1 and existing_m1.get("method") == ALLIN1_METHOD and existing_m1.get("segments"):
                continue
            todo_m1.append((tid, float(feat.get("duration_s") or 0.0)))

        if todo_m1:
            m1_results = extract_structure_allin1_batch(
                todo_m1,
                stems_dir=args.stems_dir,
                model_name=args.model,
                device=args.device,
                progress_cb=log,
            )
            for tid, m1_obj in m1_results.items():
                feat = load_track_features(tid, args.features_dir) or {}
                struct = dict(feat.get("structure")) if isinstance(feat.get("structure"), dict) else {}
                struct["allin1"] = m1_obj
                _save_features_payload({**feat, "structure": struct}, tid, args.features_dir)
            log(f"[allin1] Saved structure results for {len(m1_results)} tracks.")
        else:
            log("[allin1] All selected tracks already cached.")

    # Method 2: Audio + Lyrics Hybrid
    if "hybrid" in methods:
        for idx, r in enumerate(rows, start=1):
            tid = str(r["track_id"])
            tname = str(r["track_name"])
            feat = load_track_features(tid, args.features_dir) or {}
            struct = dict(feat.get("structure")) if isinstance(feat.get("structure"), dict) else {}
            existing_m2 = struct.get("hybrid") if isinstance(struct.get("hybrid"), dict) else None
            if not args.force and existing_m2 and existing_m2.get("method") == HYBRID_METHOD and existing_m2.get("segments"):
                continue
            cached_lyrics = struct.get("vocal_lyrics") if isinstance(struct.get("vocal_lyrics"), dict) else None
            log(f"[hybrid] ({idx}/{len(rows)}) {r['tier']} {tname} ({tid})")
            hybrid_obj, lyrics_obj = extract_structure_hybrid(
                track_id=tid,
                features=feat,
                track_name=tname,
                stems_dir=args.stems_dir,
                vocal_lyrics=cached_lyrics,
                progress_cb=log,
            )
            struct["hybrid"] = hybrid_obj
            struct["vocal_lyrics"] = lyrics_obj
            _save_features_payload({**feat, "structure": struct}, tid, args.features_dir)

    if args.report or ("allin1" in methods and "hybrid" in methods):
        _print_comparison_report(rows, args.features_dir)


if __name__ == "__main__":
    main()
