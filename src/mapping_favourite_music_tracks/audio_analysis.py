"""Separate vocals/instrumental with htdemucs and extract neural vocal pitch (torchcrepe) and beats (beat_this)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, stft

from mapping_favourite_music_tracks.ingest import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_PATH,
)

DEFAULT_STEMS_DIR = DEFAULT_DATA_DIR / "stems"
DEFAULT_FEATURES_DIR = DEFAULT_DATA_DIR / "features"

DEMUCS_SR = 44100
CREPE_SR = 16000
CREPE_HOP_SAMPLES = 400  # 25 ms (40 Hz)
BEAT_THIS_SR = 22050
BEAT_THIS_FPS = 50
LOUDNESS_BINS = 420

_DEMUCS_MODEL_CACHE = None
_BEAT_THIS_CACHE: dict[str, object] = {}


def _get_beat_this_model(checkpoint: str = "final0"):
    model = _BEAT_THIS_CACHE.get(checkpoint)
    if model is None:
        from beat_this.inference import Audio2Beats

        model = Audio2Beats(checkpoint_path=checkpoint, device="cpu", float16=False, dbn=False)
        _BEAT_THIS_CACHE[checkpoint] = model
    return model


def _get_demucs_model():
    global _DEMUCS_MODEL_CACHE
    if _DEMUCS_MODEL_CACHE is None:
        from demucs.pretrained import get_model

        model = get_model("htdemucs")
        model.eval()
        _DEMUCS_MODEL_CACHE = model
    return _DEMUCS_MODEL_CACHE


def _decode_audio_stereo(audio_path: Path, sample_rate: int = DEMUCS_SR) -> np.ndarray:
    """Decode any audio file via ffmpeg into float32 array of shape (2, num_samples)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-",
    ]
    raw = subprocess.check_output(cmd)
    data = np.frombuffer(raw, dtype=np.float32)
    if data.size == 0:
        raise RuntimeError(f"Decoded empty audio from {audio_path}")
    stereo = data.reshape(-1, 2).T.copy()
    return stereo


def _encode_stereo_opus(stereo: np.ndarray, output_path: Path, sample_rate: int = DEMUCS_SR) -> None:
    """Encode float32 stereo array (2, N) to a compact local .opus file via ffmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.opus")
    clipped = np.clip(stereo, -1.0, 1.0).T.astype(np.float32, copy=False)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        "-",
        "-c:a",
        "libopus",
        "-b:a",
        "128k",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, input=clipped.tobytes(), check=True)
    if proc.returncode != 0 or not tmp_path.exists():
        raise RuntimeError(f"ffmpeg failed encoding {output_path}")
    tmp_path.replace(output_path)


def _compute_loudness_curve(stereo: np.ndarray, num_bins: int = LOUDNESS_BINS) -> list[float]:
    """Compute normalized peak amplitude envelope (0..1) across num_bins equal slices."""
    mono = np.mean(stereo, axis=0)
    n = mono.shape[0]
    if n == 0:
        return [0.0] * num_bins
    edges = np.linspace(0, n, num_bins + 1, dtype=int)
    peaks = np.zeros(num_bins, dtype=np.float32)
    for i in range(num_bins):
        s, e = int(edges[i]), int(edges[i + 1])
        if e > s:
            peaks[i] = float(np.max(np.abs(mono[s:e])))
    max_peak = float(np.max(peaks))
    if max_peak > 1e-8:
        peaks /= max_peak
    return [round(float(v), 4) for v in peaks]


def _hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def _extract_vocal_pitch_crepe(
    vocals_stereo: np.ndarray,
    sample_rate: int = DEMUCS_SR,
    model_capacity: str = "tiny",
) -> dict[str, object]:
    """Run neural pitch tracking (torchcrepe) on the isolated vocal stem."""
    import torch
    import torchcrepe

    vocals_mono = np.mean(vocals_stereo, axis=0).astype(np.float32, copy=False)
    # Resample 44100 -> 16000 via polyphase filter (160 / 441)
    g = math.gcd(CREPE_SR, sample_rate)
    audio_16k = resample_poly(vocals_mono, CREPE_SR // g, sample_rate // g).astype(np.float32, copy=False)

    # Frame-level RMS aligned to CREPE frames so silent sections stay cleanly unvoiced
    n_frames = 1 + len(audio_16k) // CREPE_HOP_SAMPLES
    win = 1024
    padded = np.pad(audio_16k, (win // 2, win // 2))
    frame_rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        start = i * CREPE_HOP_SAMPLES
        seg = padded[start : start + win]
        frame_rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 1.0
    rms_db = 20.0 * np.log10((frame_rms + 1e-12) / (peak_rms + 1e-12))

    audio_tensor = torch.from_numpy(audio_16k).unsqueeze(0)
    with torch.no_grad():
        pitch, periodicity = torchcrepe.predict(
            audio_tensor,
            CREPE_SR,
            hop_length=CREPE_HOP_SAMPLES,
            fmin=65.0,
            fmax=1200.0,
            model=model_capacity,
            decoder=torchcrepe.decode.viterbi,
            return_periodicity=True,
            batch_size=512,
            device="cpu",
        )
        periodicity = torchcrepe.filter.median(periodicity, 3)

    pitch_np = pitch.squeeze(0).cpu().numpy()
    conf_np = periodicity.squeeze(0).cpu().numpy()

    m = min(len(pitch_np), len(conf_np), len(rms_db))
    pitch_np = pitch_np[:m]
    conf_np = conf_np[:m]
    rms_db = rms_db[:m]

    # Gate unvoiced / silent frames cleanly
    voiced_mask = (conf_np >= 0.35) & (rms_db >= -30.0) & np.isfinite(pitch_np) & (pitch_np >= 65.0)

    # Remove tiny 1-frame isolated glitches
    cleaned_mask = voiced_mask.copy()
    for i in range(1, m - 1):
        if voiced_mask[i] and not voiced_mask[i - 1] and not voiced_mask[i + 1]:
            cleaned_mask[i] = False

    midi_series: list[float | None] = []
    hz_series: list[float | None] = []
    conf_series: list[float] = []
    voiced_midis: list[float] = []

    for i in range(m):
        c = round(float(np.clip(conf_np[i], 0.0, 1.0)), 3)
        conf_series.append(c)
        if cleaned_mask[i]:
            hz = float(pitch_np[i])
            midi = _hz_to_midi(hz)
            hz_series.append(round(hz, 2))
            midi_series.append(round(midi, 2))
            voiced_midis.append(midi)
        else:
            hz_series.append(None)
            midi_series.append(None)

    if voiced_midis:
        p05 = float(np.percentile(voiced_midis, 2))
        p95 = float(np.percentile(voiced_midis, 98))
        midi_min = round(max(36.0, math.floor(p05) - 2.0), 1)
        midi_max = round(min(96.0, math.ceil(p95) + 2.0), 1)
        if midi_max - midi_min < 12.0:
            center = (midi_min + midi_max) / 2.0
            midi_min = round(center - 6.0, 1)
            midi_max = round(center + 6.0, 1)
    else:
        midi_min, midi_max = 48.0, 84.0

    return {
        "method": f"torchcrepe-{model_capacity}-viterbi",
        "hop_s": CREPE_HOP_SAMPLES / CREPE_SR,
        "midi_min": midi_min,
        "midi_max": midi_max,
        "voiced_ratio": round(len(voiced_midis) / max(1, m), 4),
        "midi": midi_series,
        "hz": hz_series,
        "confidence": conf_series,
    }


def _extract_instrumental_pitch(
    instrumental_stereo: np.ndarray,
    sample_rate: int = DEMUCS_SR,
    fmin: float = 65.0,
    fmax: float = 2000.0,
) -> dict[str, object]:
    """Compute perceptual log-frequency pitch center (65-2000 Hz) of the polyphonic instrumental stem."""
    if instrumental_stereo.ndim == 2:
        mono = np.mean(instrumental_stereo, axis=0) if instrumental_stereo.shape[0] <= 2 else np.mean(instrumental_stereo, axis=1)
    else:
        mono = instrumental_stereo
    mono = np.asarray(mono, dtype=np.float32)

    target_sr = 22050
    if sample_rate != target_sr:
        g = math.gcd(target_sr, sample_rate)
        audio_22k = resample_poly(mono, target_sr // g, sample_rate // g).astype(np.float32, copy=False)
    else:
        audio_22k = mono

    nperseg = 2048
    hop = 1024  # ~46.4 ms (~21.5 Hz)
    freqs, _, Z = stft(audio_22k, fs=target_sr, nperseg=nperseg, noverlap=nperseg - hop)
    mag = np.abs(Z)
    pwr = mag * mag
    frame_energy = pwr.sum(axis=0)
    if frame_energy.size == 0:
        return {
            "method": "log_spectral_centroid_65_2000hz",
            "hop_s": round(hop / target_sr, 5),
            "midi_min": 48.0,
            "midi_max": 84.0,
            "active_ratio": 0.0,
            "midi": [],
            "hz": [],
        }

    # Gate near-silent frames cleanly (below -35 dB from peak or bottom 10% energy)
    peak_e = float(np.max(frame_energy))
    thresh = max(peak_e * (10.0 ** (-3.5)), float(np.percentile(frame_energy, 10)))
    active_mask = frame_energy > thresh

    band_mask = (freqs >= fmin) & (freqs <= fmax)
    f_band = freqs[band_mask]
    m_band = mag[band_mask, :]
    log_f = np.log2(f_band)[:, None]

    denom = m_band.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        geo_hz = np.where(denom > 1e-12, 2.0 ** ((log_f * m_band).sum(axis=0) / np.maximum(denom, 1e-12)), np.nan)

    midi_series: list[float | None] = []
    hz_series: list[float | None] = []
    active_midis: list[float] = []

    for i in range(len(geo_hz)):
        hz = float(geo_hz[i])
        if active_mask[i] and math.isfinite(hz) and hz >= fmin:
            midi = _hz_to_midi(hz)
            hz_series.append(round(hz, 2))
            midi_series.append(round(midi, 2))
            active_midis.append(midi)
        else:
            hz_series.append(None)
            midi_series.append(None)

    if active_midis:
        p02 = float(np.percentile(active_midis, 2))
        p98 = float(np.percentile(active_midis, 98))
        midi_min = round(max(36.0, math.floor(p02) - 2.0), 1)
        midi_max = round(min(96.0, math.ceil(p98) + 2.0), 1)
        if midi_max - midi_min < 12.0:
            center = (midi_min + midi_max) / 2.0
            midi_min = round(center - 6.0, 1)
            midi_max = round(center + 6.0, 1)
    else:
        midi_min, midi_max = 48.0, 84.0

    return {
        "method": "log_spectral_centroid_65_2000hz",
        "hop_s": round(hop / target_sr, 5),
        "midi_min": midi_min,
        "midi_max": midi_max,
        "active_ratio": round(len(active_midis) / max(1, len(geo_hz)), 4),
        "midi": midi_series,
        "hz": hz_series,
    }


def ensure_instrumental_pitch(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache instrumental_pitch from an existing instrumental stem if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    if isinstance(existing.get("instrumental_pitch"), dict) and isinstance(existing["instrumental_pitch"].get("midi"), list):
        return existing
    inst_path = get_stem_paths(track_id, stems_dir)["instrumental"]
    if not inst_path.exists() or inst_path.stat().st_size == 0:
        return existing
    inst_stereo = _decode_audio_stereo(inst_path, sample_rate=22050)
    inst_pitch = _extract_instrumental_pitch(inst_stereo, sample_rate=22050)
    payload = {**existing, "instrumental_pitch": inst_pitch}
    _save_features_payload(payload, track_id, features_dir)
    return payload


def _extract_vocal_energy(
    vocals_stereo: np.ndarray,
    sample_rate: int = DEMUCS_SR,
    window_s: float = 8.0,
    step_s: float = 2.0,
) -> dict[str, object]:
    """Compute per-window vocal projection energy (1.5-4.5 kHz vs 150-800 Hz dB) on active singing windows."""
    if vocals_stereo.ndim == 2:
        mono = np.mean(vocals_stereo, axis=0) if vocals_stereo.shape[0] <= 2 else np.mean(vocals_stereo, axis=1)
    else:
        mono = vocals_stereo
    mono = np.asarray(mono, dtype=np.float32)

    target_sr = 22050
    if sample_rate != target_sr:
        g = math.gcd(target_sr, sample_rate)
        audio_22k = resample_poly(mono, target_sr // g, sample_rate // g).astype(np.float32, copy=False)
    else:
        audio_22k = mono

    freqs, times, Z = stft(audio_22k, fs=target_sr, nperseg=1024, noverlap=512)
    pwr = np.abs(Z) ** 2
    frame_energy = pwr.sum(axis=0)
    if frame_energy.size == 0 or times.size == 0:
        return {
            "method": "band_ratio_1500_4500_vs_150_800hz",
            "window_s": window_s,
            "step_s": step_s,
            "window_times": [],
            "window_db": [],
        }

    thresh = float(np.percentile(frame_energy, 50))
    lo_mask = (freqs >= 150.0) & (freqs <= 800.0)
    hi_mask = (freqs >= 1500.0) & (freqs <= 4500.0)
    lo_e = pwr[lo_mask, :].sum(axis=0) + 1e-12
    hi_e = pwr[hi_mask, :].sum(axis=0) + 1e-12
    eff_db = 10.0 * np.log10(hi_e / lo_e)

    win_times: list[float] = []
    win_dbs: list[float] = []
    dur = float(times[-1])
    t0 = 0.0
    while t0 + window_s <= dur:
        mask = (times >= t0) & (times <= t0 + window_s) & (frame_energy > thresh)
        if int(mask.sum()) >= 40:
            win_times.append(round(t0 + window_s / 2.0, 2))
            win_dbs.append(round(float(np.median(eff_db[mask])), 2))
        t0 += step_s

    return {
        "method": "band_ratio_1500_4500_vs_150_800hz",
        "window_s": window_s,
        "step_s": step_s,
        "window_times": win_times,
        "window_db": win_dbs,
    }


def ensure_vocal_energy(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache vocal_energy from an existing vocal stem if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    if isinstance(existing.get("vocal_energy"), dict) and isinstance(existing["vocal_energy"].get("window_db"), list):
        return existing
    voc_path = get_stem_paths(track_id, stems_dir)["vocals"]
    if not voc_path.exists() or voc_path.stat().st_size == 0:
        return existing
    voc_stereo = _decode_audio_stereo(voc_path, sample_rate=22050)
    vocal_energy = _extract_vocal_energy(voc_stereo, sample_rate=22050)
    payload = {**existing, "vocal_energy": vocal_energy}
    _save_features_payload(payload, track_id, features_dir)
    return payload


def _extract_beats_beat_this(
    audio: np.ndarray,
    sample_rate: int = BEAT_THIS_SR,
    checkpoint: str = "final0",
) -> dict[str, object]:
    """Run neural beat & downbeat tracking (Beat This!) on an audio array (1D mono or 2D stereo)."""
    import torch

    if audio.ndim == 2:
        # Handle both (2, N) and (N, 2)
        mono = np.mean(audio, axis=0) if audio.shape[0] <= 2 else np.mean(audio, axis=1)
    else:
        mono = audio
    mono = np.asarray(mono, dtype=np.float32)

    tracker = _get_beat_this_model(checkpoint=checkpoint)
    spect = tracker.signal2spect(mono, sample_rate)
    beat_logits, downbeat_logits = tracker.spect2frames(spect)
    beat_times_np, downbeat_times_np = tracker.frames2beats(beat_logits, downbeat_logits)

    beat_probs = torch.sigmoid(beat_logits).detach().cpu().numpy()
    n_frames = len(beat_probs)

    beat_list = [round(float(t), 3) for t in beat_times_np]
    downbeat_list = [round(float(t), 3) for t in downbeat_times_np]
    conf_list: list[float] = []
    for t in beat_times_np:
        idx = int(round(float(t) * BEAT_THIS_FPS))
        idx = max(0, min(n_frames - 1, idx)) if n_frames > 0 else 0
        conf_list.append(round(float(beat_probs[idx]), 3) if n_frames > 0 else 1.0)

    bpm: float | None = None
    bpm_std: float | None = None
    if len(beat_times_np) >= 2:
        ibis = np.diff(beat_times_np)
        valid = ibis[(ibis >= 0.2) & (ibis <= 2.0)]
        if valid.size > 0:
            med_ibi = float(np.median(valid))
            # Beat This! frames are quantized to 20ms (50 fps), so use the trimmed mean
            # of inlier IBIs (within 15% of median) for sub-frame BPM accuracy.
            inliers = valid[np.abs(valid - med_ibi) <= 0.15 * med_ibi]
            mean_ibi = float(np.mean(inliers)) if inliers.size > 0 else med_ibi
            bpm = round(60.0 / mean_ibi, 1)
            if inliers.size >= 2:
                bpm_std = round(float(np.std(60.0 / inliers)), 2)
            else:
                bpm_std = 0.0

    beats_per_bar: int | None = None
    if len(downbeat_times_np) >= 2 and len(beat_times_np) >= 2:
        # Count beats per bar using nearest beat index of each downbeat
        db_indices = [int(np.argmin(np.abs(beat_times_np - dt))) for dt in downbeat_times_np]
        bar_lens = np.diff(db_indices)
        bar_lens = bar_lens[(bar_lens >= 2) & (bar_lens <= 12)]
        if bar_lens.size > 0:
            beats_per_bar = int(round(float(np.median(bar_lens))))

    return {
        "method": f"beat_this-{checkpoint}",
        "bpm": bpm,
        "bpm_std": bpm_std,
        "beats_per_bar": beats_per_bar,
        "beat_count": len(beat_list),
        "downbeat_count": len(downbeat_list),
        "beat_times": beat_list,
        "downbeat_times": downbeat_list,
        "beat_confidence": conf_list,
    }


def get_stem_paths(track_id: str, stems_dir: Path = DEFAULT_STEMS_DIR) -> dict[str, Path]:
    track_dir = stems_dir / track_id
    return {
        "vocals": track_dir / "vocals.opus",
        "instrumental": track_dir / "instrumental.opus",
    }


def get_features_path(track_id: str, features_dir: Path = DEFAULT_FEATURES_DIR) -> Path:
    return features_dir / f"{track_id}.json"


def has_extracted_stems(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> bool:
    stems = get_stem_paths(track_id, stems_dir)
    feat = get_features_path(track_id, features_dir)
    if not (
        feat.exists()
        and stems["vocals"].exists()
        and stems["vocals"].stat().st_size > 0
        and stems["instrumental"].exists()
        and stems["instrumental"].stat().st_size > 0
    ):
        return False
    try:
        data = json.loads(feat.read_text(encoding="utf-8"))
        return bool(data.get("vocal_pitch"))
    except Exception:
        return False


def has_extracted_beats(
    track_id: str,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> bool:
    feat = get_features_path(track_id, features_dir)
    if not feat.exists():
        return False
    try:
        data = json.loads(feat.read_text(encoding="utf-8"))
        beats = data.get("beats")
        return isinstance(beats, dict) and isinstance(beats.get("beat_times"), list)
    except Exception:
        return False


def get_track_bpm(
    track_id: str,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> float | None:
    feat = get_features_path(track_id, features_dir)
    if not feat.exists():
        return None
    try:
        data = json.loads(feat.read_text(encoding="utf-8"))
        beats = data.get("beats")
        if isinstance(beats, dict) and beats.get("bpm") is not None:
            return float(beats["bpm"])
    except Exception:
        pass
    return None


def _save_features_payload(payload: dict, track_id: str, features_dir: Path = DEFAULT_FEATURES_DIR) -> None:
    features_dir.mkdir(parents=True, exist_ok=True)
    feat_path = get_features_path(track_id, features_dir)
    tmp_path = feat_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp_path.replace(feat_path)


def extract_beats_for_track(
    audio_path: Path,
    track_id: str,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    checkpoint: str = "final0",
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Extract neural beats & downbeats (Beat This!) and merge into data/features/<track_id>.json."""

    def report(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    report("Decoding audio for neural beat tracking...")
    mix_stereo = _decode_audio_stereo(audio_path, sample_rate=BEAT_THIS_SR)
    duration_s = round(mix_stereo.shape[1] / BEAT_THIS_SR, 3)

    report(f"Tracking beats & downbeats with Beat This! ({checkpoint})...")
    beats = _extract_beats_beat_this(mix_stereo, sample_rate=BEAT_THIS_SR, checkpoint=checkpoint)

    existing = load_track_features(track_id, features_dir) or {}
    loudness = existing.get("loudness") if isinstance(existing.get("loudness"), dict) else {}
    if "full" not in loudness:
        loudness["full"] = _compute_loudness_curve(mix_stereo, LOUDNESS_BINS)

    payload = {
        **existing,
        "version": max(1, int(existing.get("version", 1))),
        "track_id": track_id,
        "duration_s": existing.get("duration_s") or duration_s,
        "loudness_bins": existing.get("loudness_bins") or LOUDNESS_BINS,
        "loudness": loudness,
        "beats": beats,
    }
    _save_features_payload(payload, track_id, features_dir)
    report("Done")
    return payload


def load_track_features(track_id: str, features_dir: Path = DEFAULT_FEATURES_DIR) -> dict | None:
    feat = get_features_path(track_id, features_dir)
    if not feat.exists():
        return None
    return json.loads(feat.read_text(encoding="utf-8"))


def separate_and_analyze_track(
    audio_path: Path,
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    crepe_model: str = "tiny",
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Separate vocals/instrumental with htdemucs and extract loudness + neural vocal pitch."""
    import torch
    from demucs.apply import apply_model

    def report(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    report("Decoding audio...")
    mix_stereo = _decode_audio_stereo(audio_path, sample_rate=DEMUCS_SR)
    duration_s = round(mix_stereo.shape[1] / DEMUCS_SR, 3)

    report("Loading htdemucs model...")
    model = _get_demucs_model()
    source_names = list(model.sources)
    vocals_idx = source_names.index("vocals")

    report("Separating vocals & instrumental with htdemucs...")
    mix_tensor = torch.from_numpy(mix_stereo).unsqueeze(0)
    with torch.no_grad():
        sources = apply_model(
            model,
            mix_tensor,
            device="cpu",
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )[0]

    vocals_stereo = sources[vocals_idx].cpu().numpy()
    instrumental_stereo = (sources.sum(dim=0) - sources[vocals_idx]).cpu().numpy()

    report("Saving vocals & instrumental audio stems...")
    stem_paths = get_stem_paths(track_id, stems_dir)
    _encode_stereo_opus(vocals_stereo, stem_paths["vocals"], sample_rate=DEMUCS_SR)
    _encode_stereo_opus(instrumental_stereo, stem_paths["instrumental"], sample_rate=DEMUCS_SR)

    report("Computing loudness envelopes...")
    loudness = {
        "full": _compute_loudness_curve(mix_stereo, LOUDNESS_BINS),
        "vocals": _compute_loudness_curve(vocals_stereo, LOUDNESS_BINS),
        "instrumental": _compute_loudness_curve(instrumental_stereo, LOUDNESS_BINS),
    }

    report(f"Tracking vocal pitch with torchcrepe ({crepe_model})...")
    vocal_pitch = _extract_vocal_pitch_crepe(
        vocals_stereo,
        sample_rate=DEMUCS_SR,
        model_capacity=crepe_model,
    )

    report("Computing instrumental pitch center...")
    instrumental_pitch = _extract_instrumental_pitch(
        instrumental_stereo,
        sample_rate=DEMUCS_SR,
    )

    report("Computing vocal energy windows...")
    vocal_energy = _extract_vocal_energy(
        vocals_stereo,
        sample_rate=DEMUCS_SR,
    )

    existing = load_track_features(track_id, features_dir) or {}
    beats = existing.get("beats")
    if not isinstance(beats, dict) or not isinstance(beats.get("beat_times"), list):
        report("Tracking beats & downbeats with Beat This!...")
        beats = _extract_beats_beat_this(mix_stereo, sample_rate=DEMUCS_SR)

    payload = {
        "version": 1,
        "track_id": track_id,
        "duration_s": duration_s,
        "separator": "htdemucs",
        "loudness_bins": LOUDNESS_BINS,
        "loudness": loudness,
        "vocal_pitch": vocal_pitch,
        "vocal_energy": vocal_energy,
        "instrumental_pitch": instrumental_pitch,
        "beats": beats,
    }

    _save_features_payload(payload, track_id, features_dir)

    report("Done")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="extract-stems",
        description="Separate vocals/instrumental (htdemucs) and extract neural vocal pitch (torchcrepe).",
    )
    parser.add_argument("track_ids", nargs="*", help="Track ID(s) or substring(s) of track name to process.")
    parser.add_argument("--all", action="store_true", help="Process all downloaded tracks in manifest.csv.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if stems/features already exist.")
    parser.add_argument("--crepe-model", default="tiny", choices=("tiny", "full"), help="torchcrepe model size.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--stems-dir", type=Path, default=DEFAULT_STEMS_DIR)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    args = parser.parse_args(argv)

    if not args.all and not args.track_ids:
        parser.error("Provide one or more track IDs/name queries, or pass --all.")

    df = pd.read_csv(args.manifest, dtype=str, keep_default_na=False) if args.manifest.exists() else pd.DataFrame()
    targets: list[tuple[str, str, Path]] = []

    if args.all:
        for _, row in df.iterrows():
            sid = row.get("spotify_id", "").strip()
            ap = Path(row.get("audio_path", "").strip())
            if sid and ap.exists():
                targets.append((sid, f"{row.get('artist_names', '')} - {row.get('track_name', '')}", ap))
    else:
        for query in args.track_ids:
            q_low = query.lower()
            matched = False
            for _, row in df.iterrows():
                sid = row.get("spotify_id", "").strip()
                tname = row.get("track_name", "").strip()
                aname = row.get("artist_names", "").strip()
                if sid == query or q_low in tname.lower() or q_low in f"{aname} {tname}".lower():
                    ap = Path(row.get("audio_path", "").strip())
                    if not ap.exists():
                        ap = args.audio_dir / f"{sid}.opus"
                    if ap.exists():
                        targets.append((sid, f"{aname} - {tname}", ap))
                        matched = True
            if not matched:
                cand = args.audio_dir / f"{query}.opus"
                if cand.exists():
                    targets.append((query, query, cand))
                else:
                    print(f"[skip] Could not find track matching: {query}")

    # Deduplicate preserving order
    seen: set[str] = set()
    unique_targets = []
    for item in targets:
        if item[0] not in seen:
            seen.add(item[0])
            unique_targets.append(item)

    for sid, label, ap in unique_targets:
        if not args.force and has_extracted_stems(sid, args.stems_dir, args.features_dir):
            print(f"[cached] {label} ({sid})")
            continue
        print(f"[extract] {label} ({sid})...")
        separate_and_analyze_track(
            audio_path=ap,
            track_id=sid,
            stems_dir=args.stems_dir,
            features_dir=args.features_dir,
            crepe_model=args.crepe_model,
            progress_cb=lambda m: print(f"  -> {m}"),
        )
        print(f"[done] {label} ({sid})")


def main_beats(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="extract-beats",
        description="Extract neural beats & downbeats (Beat This!) for downloaded tracks.",
    )
    parser.add_argument("track_ids", nargs="*", help="Track ID(s) or substring(s) of track name to process.")
    parser.add_argument("--annotated", action="store_true", help="Process all tracks annotated in annotations.json.")
    parser.add_argument("--all", action="store_true", help="Process all downloaded tracks in manifest.csv.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if beats already exist.")
    parser.add_argument("--checkpoint", default="final0", help="Beat This! checkpoint name (default: final0).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_DIR / "annotations.json")
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    args = parser.parse_args(argv)

    if not args.all and not args.annotated and not args.track_ids:
        parser.error("Provide track IDs/name queries, --annotated, or --all.")

    df = pd.read_csv(args.manifest, dtype=str, keep_default_na=False) if args.manifest.exists() else pd.DataFrame()
    manifest_map: dict[str, tuple[str, Path]] = {}
    for _, row in df.iterrows():
        sid = row.get("spotify_id", "").strip()
        if not sid:
            continue
        ap = Path(row.get("audio_path", "").strip())
        if not ap.exists():
            ap = args.audio_dir / f"{sid}.opus"
        if ap.exists():
            label = f"{row.get('artist_names', '').strip()} - {row.get('track_name', '').strip()}"
            manifest_map[sid] = (label, ap)

    targets: list[tuple[str, str, Path]] = []
    if args.all:
        for sid, (label, ap) in manifest_map.items():
            targets.append((sid, label, ap))
    elif args.annotated:
        if not args.annotations.exists():
            raise SystemExit(f"Annotations file not found: {args.annotations}")
        ann = json.loads(args.annotations.read_text(encoding="utf-8"))
        for sid, entry in (ann.get("tracks") or {}).items():
            if not isinstance(entry, dict):
                continue
            if not (entry.get("items") or entry.get("tier") or entry.get("track_note")):
                continue
            if sid in manifest_map:
                label, ap = manifest_map[sid]
                targets.append((sid, label, ap))
            else:
                cand = args.audio_dir / f"{sid}.opus"
                if cand.exists():
                    label = f"{entry.get('artist_names', '')} - {entry.get('track_name', sid)}"
                    targets.append((sid, label, cand))
                else:
                    print(f"[skip] Audio not found for annotated track {sid}")
    else:
        for query in args.track_ids:
            q_low = query.lower()
            matched = False
            for sid, (label, ap) in manifest_map.items():
                if sid == query or q_low in label.lower():
                    targets.append((sid, label, ap))
                    matched = True
            if not matched:
                cand = args.audio_dir / f"{query}.opus"
                if cand.exists():
                    targets.append((query, query, cand))
                else:
                    print(f"[skip] Could not find track matching: {query}")

    seen: set[str] = set()
    unique_targets = []
    for item in targets:
        if item[0] not in seen:
            seen.add(item[0])
            unique_targets.append(item)

    for sid, label, ap in unique_targets:
        if not args.force and has_extracted_beats(sid, args.features_dir):
            bpm = get_track_bpm(sid, args.features_dir)
            print(f"[cached] {label} ({sid}) -> {bpm} BPM")
            continue
        print(f"[beats] {label} ({sid})...")
        payload = extract_beats_for_track(
            audio_path=ap,
            track_id=sid,
            features_dir=args.features_dir,
            checkpoint=args.checkpoint,
            progress_cb=lambda m: print(f"  -> {m}"),
        )
        b = payload["beats"]
        print(
            f"[done] {label}: {b['bpm']} BPM (±{b['bpm_std']}), "
            f"{b['beat_count']} beats, {b['downbeat_count']} downbeats ({b['beats_per_bar']}/bar)"
        )


if __name__ == "__main__":
    main()
