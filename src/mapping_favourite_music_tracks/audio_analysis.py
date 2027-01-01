"""Separate 6 stems with htdemucs_6s and extract neural vocal pitch (torchcrepe) and beats (beat_this)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

from mapping_favourite_music_tracks.ingest import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_PATH,
)

DEFAULT_STEMS_DIR = DEFAULT_DATA_DIR / "stems"
DEFAULT_FEATURES_DIR = DEFAULT_DATA_DIR / "features"

DEMUCS_MODEL_NAME = "htdemucs_6s"
DEMUCS_STEM_NAMES = ("vocals", "drums", "bass", "guitar", "piano", "other")
ALL_STEM_SOURCES = ("vocals", "instrumental", "drums", "bass", "guitar", "piano", "other")

DEMUCS_SR = 44100
CREPE_SR = 16000
CREPE_HOP_SAMPLES = 400  # 25 ms (40 Hz)
BEAT_THIS_SR = 22050
BEAT_THIS_FPS = 50
LOUDNESS_BINS = 420

_DEMUCS_MODEL_CACHE: dict[str, object] = {}
_BEAT_THIS_CACHE: dict[str, object] = {}


def _get_beat_this_model(checkpoint: str = "final0"):
    model = _BEAT_THIS_CACHE.get(checkpoint)
    if model is None:
        from beat_this.inference import Audio2Beats

        model = Audio2Beats(checkpoint_path=checkpoint, device="cpu", float16=False, dbn=False)
        _BEAT_THIS_CACHE[checkpoint] = model
    return model


def _get_demucs_model(model_name: str = DEMUCS_MODEL_NAME):
    model = _DEMUCS_MODEL_CACHE.get(model_name)
    if model is None:
        from demucs.pretrained import get_model

        model = get_model(model_name)
        model.eval()
        _DEMUCS_MODEL_CACHE[model_name] = model
    return model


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


def _decode_audio_mono(audio_path: Path, sample_rate: int = 22050) -> np.ndarray:
    """Decode any audio file via ffmpeg directly into a mono float32 1D array."""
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
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]
    raw = subprocess.check_output(cmd)
    data = np.frombuffer(raw, dtype=np.float32)
    if data.size == 0:
        raise RuntimeError(f"Decoded empty audio from {audio_path}")
    return data.copy()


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


def _alt_tab_sscale(val: float, lo: float, hi: float) -> float:
    return float(np.clip((val - lo) / max(1e-6, hi - lo), 0.0, 1.0))


def _alt_tab_tempo_groove(bpm: float | None) -> float:
    if bpm is None or not math.isfinite(bpm) or bpm <= 0:
        return 0.5
    if 86.0 <= bpm <= 125.0:
        return 1.0
    if 73.0 <= bpm < 86.0:
        return 0.65 + 0.35 * ((bpm - 73.0) / 13.0)
    if 125.0 < bpm <= 145.0:
        return 1.0 - 0.55 * ((bpm - 125.0) / 20.0)
    if bpm < 73.0:
        return max(0.30, 0.65 - 0.35 * ((73.0 - bpm) / 13.0))
    return max(0.25, 0.45 - 0.20 * ((bpm - 145.0) / 20.0))


def _alt_tab_env_at_times(sig: np.ndarray, times: np.ndarray, win_s: float, sr: int) -> np.ndarray:
    w = max(1, int(round(win_s * sr)))
    sq = sig.astype(np.float64) ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    c_idx = (times * sr).astype(int)
    i0 = np.clip(c_idx - w // 2, 0, len(sig))
    i1 = np.clip(i0 + w, 0, len(sig))
    cnt = np.maximum(1, i1 - i0)
    return np.sqrt((cs[i1] - cs[i0]) / cnt + 1e-12).astype(np.float32)


def _alt_tab_smooth_vocal_flow(
    midi_raw: np.ndarray,
    conf_raw: np.ndarray,
    voc_rms_50ms: np.ndarray,
    hop_vp: float = 0.025,
    hop_env: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(midi_raw)
    t_vp = np.arange(n) * hop_vp
    t_env = np.arange(len(voc_rms_50ms)) * hop_env
    voc_25 = np.interp(t_vp, t_env, voc_rms_50ms)

    v_floor = max(0.012, float(np.percentile(voc_25, 35))) if len(voc_25) else 0.012
    m = midi_raw.copy()
    m[(conf_raw < 0.50) | (voc_25 < v_floor)] = np.nan

    for i in range(2, n - 2):
        if math.isfinite(m[i]):
            nb = [m[k] for k in (i - 2, i - 1, i + 1, i + 2) if math.isfinite(m[k])]
            if len(nb) >= 2 and abs(m[i] - float(np.median(nb))) > 4.5:
                m[i] = float(np.median(nb))

    br = m.copy()
    isn = ~np.isfinite(br)
    i = 0
    while i < n:
        if isn[i]:
            j = i
            while j < n and isn[j]:
                j += 1
            if 1 <= (j - i) <= 4 and i > 0 and j < n and math.isfinite(br[i - 1]) and math.isfinite(br[j]):
                if abs(br[j] - br[i - 1]) <= 3.0:
                    br[i:j] = np.linspace(br[i - 1], br[j], j - i + 2)[1:-1]
            i = j
        else:
            i += 1

    flow_st_25 = np.zeros(n, dtype=np.float32)
    clean_midi_25 = np.full(n, np.nan, dtype=np.float32)
    phrase_dur_25 = np.zeros(n, dtype=np.float32)

    i = 0
    while i < n:
        if not math.isfinite(br[i]):
            i += 1
            continue
        j = i
        while j < n and math.isfinite(br[j]):
            j += 1
        length = j - i
        if length >= 14:
            seg = uniform_filter1d(
                median_filter(br[i:j], size=min(5, length), mode="nearest"),
                size=min(7, length),
                mode="nearest",
            )
            leaps = np.where(np.abs(np.diff(seg)) > 0.70)[0]
            starts = np.concatenate([[0], leaps + 1])
            ends = np.concatenate([leaps + 1, [length]])
            for s0, e0 in zip(starts, ends):
                slen = int(e0 - s0)
                if slen >= 14:
                    sub = seg[s0:e0]
                    clean_midi_25[i + s0 : i + e0] = sub
                    phrase_dur_25[i + s0 : i + e0] = slen * hop_vp
                    for k in range(slen):
                        a = max(0, k - 24)
                        b = min(slen, k + 25)
                        w = sub[a:b]
                        lo_m, hi_m = float(np.min(w)), float(np.max(w))
                        span = hi_m - lo_m
                        if span >= 1.2:
                            bins = np.linspace(lo_m, hi_m + 1e-4, 6)
                            occ = float(np.mean([np.any((w >= bins[bi]) & (w < bins[bi + 1])) for bi in range(5)]))
                            vel = np.abs(np.diff(w)) / hop_vp
                            smooth_trav = float(np.sum(np.abs(np.diff(w))[(vel >= 2.0) & (vel <= 26.0)]))
                            eff_st = min(span, 0.80 * smooth_trav) * occ
                        else:
                            eff_st = 0.0
                        flow_st_25[i + s0 + k] = eff_st
        elif length >= 5:
            clean_midi_25[i:j] = median_filter(br[i:j], size=min(3, length), mode="nearest")
            phrase_dur_25[i:j] = length * hop_vp
        i = j

    return clean_midi_25, phrase_dur_25, flow_st_25


def _extract_alt_tab_predictions(
    mix_mono: np.ndarray,
    voc_mono: np.ndarray,
    inst_mono: np.ndarray,
    features: dict,
    sample_rate: int = 22050,
) -> dict[str, object]:
    """Compute time-varying Alt-Tab probability curve and top-3 predicted notice points with confidence."""
    sr = sample_rate
    hop_env = 0.05
    eval_step = 1.0
    n = min(len(mix_mono), len(voc_mono), len(inst_mono))
    if n < sr * 8:
        return {"version": 1, "method": "alt_tab_6metric_v1", "step_s": eval_step, "start_s": 0.0, "track_confidence": 0.0, "curve": [], "peaks": []}

    mix_mono = np.asarray(mix_mono[:n], dtype=np.float32)
    voc_mono = np.asarray(voc_mono[:n], dtype=np.float32)
    inst_mono = np.asarray(inst_mono[:n], dtype=np.float32)
    dur = n / sr
    n_env = int(dur / hop_env)
    t_env = np.arange(n_env) * hop_env

    # Perceptual loudness normalization (>120 Hz active RMS -> 0.15)
    sos_hp = butter(2, 120, btype="highpass", fs=sr, output="sos")
    mix_k = sosfiltfilt(sos_hp, mix_mono)
    mix_k_env = _alt_tab_env_at_times(mix_k, t_env, 0.4, sr)
    active = mix_k_env > (float(np.max(mix_k_env)) * 0.1)
    ref_rms = float(np.sqrt(np.mean(mix_k_env[active] ** 2))) if active.any() else float(np.sqrt(np.mean(mix_k_env ** 2)) + 1e-6)
    gain = 0.15 / max(ref_rms, 1e-6)
    mix_n = mix_mono * gain
    voc_n = voc_mono * gain
    inst_n = inst_mono * gain

    sos_kick = butter(4, [45, 155], btype="bandpass", fs=sr, output="sos")
    sos_snare = butter(4, [200, 3200], btype="bandpass", fs=sr, output="sos")
    sos_voc_mid = butter(4, [400, 3400], btype="bandpass", fs=sr, output="sos")
    sos_voc_hi = butter(4, [1500, 4500], btype="bandpass", fs=sr, output="sos")
    sos_voc_lo = butter(4, [150, 800], btype="bandpass", fs=sr, output="sos")

    kick_fast = _alt_tab_env_at_times(sosfiltfilt(sos_kick, inst_n), t_env, 0.030, sr)
    snare_fast = _alt_tab_env_at_times(sosfiltfilt(sos_snare, inst_n), t_env, 0.025, sr)
    mix_rms = _alt_tab_env_at_times(mix_n, t_env, 0.100, sr)
    voc_rms = _alt_tab_env_at_times(voc_n, t_env, 0.100, sr)
    inst_mid_rms = _alt_tab_env_at_times(sosfiltfilt(sos_voc_mid, inst_n), t_env, 0.100, sr)
    voc_mid_rms = _alt_tab_env_at_times(sosfiltfilt(sos_voc_mid, voc_n), t_env, 0.100, sr)
    voc_hi_rms = _alt_tab_env_at_times(sosfiltfilt(sos_voc_hi, voc_n), t_env, 0.100, sr)
    voc_lo_rms = _alt_tab_env_at_times(sosfiltfilt(sos_voc_lo, voc_n), t_env, 0.100, sr)

    # Chroma for hook recurrence
    freqs, t_stft, Z = stft(mix_n, fs=sr, nperseg=4096, noverlap=4096 - 1102)
    mag = np.abs(Z)
    valid_f = (freqs >= 65.0) & (freqs <= 2100.0)
    f_v = freqs[valid_f]
    m_v = mag[valid_f, :]
    pcs = np.mod(np.round(69.0 + 12.0 * np.log2(f_v / 440.0)).astype(int), 12)
    chroma_raw = np.zeros((12, mag.shape[1]), dtype=np.float32)
    for pc in range(12):
        mask = pcs == pc
        if mask.any():
            chroma_raw[pc] = m_v[mask, :].sum(axis=0)
    chroma = np.zeros((12, n_env), dtype=np.float32)
    for pc in range(12):
        chroma[pc] = np.interp(t_env, t_stft, chroma_raw[pc])
    chroma /= np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8

    mix_db = 20.0 * np.log10(mix_rms + 1e-5)
    voc_db = 20.0 * np.log10(voc_rms + 1e-5)
    kick_db = 20.0 * np.log10(kick_fast + 1e-5)
    snare_db = 20.0 * np.log10(snare_fast + 1e-5)
    proj_db = 20.0 * np.log10((voc_hi_rms + 1e-5) / (voc_lo_rms + 1e-5))
    snr_db = 20.0 * np.log10((voc_mid_rms + 1e-5) / (inst_mid_rms + 1e-5))

    beats_dict = features.get("beats") or {}
    beat_times = np.array(beats_dict.get("beat_times") or [], dtype=float)
    beat_conf = np.array(beats_dict.get("beat_confidence") or [], dtype=float)
    bpm = beats_dict.get("bpm")
    t_groove = _alt_tab_tempo_groove(float(bpm) if bpm is not None else None)

    ibis = np.diff(beat_times) if len(beat_times) >= 2 else np.array([0.5])
    valid_ibis = ibis[(ibis >= 0.2) & (ibis <= 2.0)]
    med_ibi = float(np.median(valid_ibis)) if valid_ibis.size else 0.5
    beat_impact = np.zeros(len(beat_times), dtype=np.float32)
    for bi, bt in enumerate(beat_times):
        ibi = float(ibis[bi]) if bi < len(ibis) else med_ibi
        if not (0.22 <= ibi <= 1.6):
            continue
        on_m = (t_env >= bt - 0.05) & (t_env <= bt + 0.06)
        off_m = (t_env >= bt + 0.35 * ibi) & (t_env <= bt + 0.70 * ibi)
        if not (on_m.any() and off_m.any()):
            continue
        k_on_db = float(np.max(kick_db[on_m]))
        k_off_db = float(np.median(kick_db[off_m]))
        s_on_db = float(np.max(snare_db[on_m]))
        s_off_db = float(np.median(snare_db[off_m]))
        k_lvl = _alt_tab_sscale(k_on_db, -17.0, -6.5)
        s_lvl = _alt_tab_sscale(s_on_db, -24.5, -17.0)
        mod_depth = _alt_tab_sscale(0.5 * max(0.0, k_on_db - k_off_db) + 0.5 * max(0.0, s_on_db - s_off_db), 2.5, 10.0)
        conf = float(beat_conf[bi]) if bi < len(beat_conf) else 0.8
        beat_impact[bi] = (0.52 * k_lvl + 0.48 * s_lvl) * (0.25 + 0.75 * mod_depth) * (0.4 + 0.6 * conf)

    vp = features.get("vocal_pitch") or {}
    hop_vp = float(vp.get("hop_s", 0.025))
    midi_raw = np.array([np.nan if x is None else float(x) for x in (vp.get("midi") or [])], dtype=float)
    conf_raw = np.array(vp.get("confidence") or np.ones(len(midi_raw)), dtype=float)
    clean_midi, phrase_dur, flow_st = _alt_tab_smooth_vocal_flow(midi_raw, conf_raw, voc_rms, hop_vp=hop_vp, hop_env=hop_env)
    t_vp = np.arange(len(midi_raw)) * hop_vp

    win_meds = []
    for t0 in np.arange(0.0, max(1.0, dur - 10.0), 2.0):
        wm = (t_vp >= t0) & (t_vp < t0 + 10.0)
        sub = clean_midi[wm]
        v = np.isfinite(sub)
        if v.sum() >= 0.35 * max(1, int(wm.sum())):
            win_meds.append(float(np.median(sub[v])))
    track_win_p50 = float(np.median(win_meds)) if len(win_meds) >= 3 else 62.0

    all_voiced = clean_midi[np.isfinite(clean_midi)]
    track_voc_p85 = float(np.percentile(voc_db, 85)) if len(voc_db) else -18.0
    track_mix_p90 = float(np.percentile(mix_db, 90)) if len(mix_db) else -10.0
    track_mix_p25 = float(np.percentile(mix_db, 25)) if len(mix_db) else -18.0

    ip = features.get("instrumental_pitch") or {}
    ip_hz = np.array([np.nan if x is None else float(x) for x in (ip.get("hz") or [])], dtype=float)
    ip_hop = float(ip.get("hop_s", 1024 / 22050))
    t_ip = np.arange(len(ip_hz)) * ip_hop
    valid_ip = ip_hz[np.isfinite(ip_hz)]
    global_ip_med = float(np.median(valid_ip)) if valid_ip.size else 350.0
    global_ip_a3 = float(np.mean(valid_ip >= 220.0)) if valid_ip.size else 0.85

    start_s = 6.0
    end_s = max(start_s + 2.0, dur - 10.0)
    eval_times = np.arange(start_s, end_s, eval_step)
    n_eval = len(eval_times)

    c_emb = np.zeros((n_eval, 12), dtype=np.float32)
    for idx, t in enumerate(eval_times):
        cm = (t_env >= max(0.0, t - 3.0)) & (t_env < min(dur, t + 3.0))
        if cm.any():
            v = chroma[:, cm].mean(axis=1)
            c_emb[idx] = v / (float(np.linalg.norm(v)) + 1e-8)
    sim_mat = c_emb @ c_emb.T

    m_beat = np.zeros(n_eval, dtype=np.float32)
    m_flow = np.zeros(n_eval, dtype=np.float32)
    m_proj = np.zeros(n_eval, dtype=np.float32)
    m_soar = np.zeros(n_eval, dtype=np.float32)
    m_drop = np.zeros(n_eval, dtype=np.float32)
    m_found = np.zeros(n_eval, dtype=np.float32)

    for idx, t in enumerate(eval_times):
        em_sust = (t_env >= max(0.0, t - 7.5)) & (t_env < min(dur, t + 1.5))
        vm_sust = (t_vp >= max(0.0, t - 7.5)) & (t_vp < min(dur, t + 1.5))
        em_now = (t_env >= max(0.0, t - 0.5)) & (t_env < min(dur, t + 3.0))
        vm_now = (t_vp >= max(0.0, t - 0.5)) & (t_vp < min(dur, t + 3.0))
        if not (em_now.any() and vm_now.any()):
            continue

        bm = (beat_times >= t - 0.5) & (beat_times < t + 3.5)
        if int(bm.sum()) >= 3:
            b_sub = beat_times[bm]
            ib = np.diff(b_sub)
            mi = float(np.median(ib)) if ib.size else 0.5
            steady = float(np.mean(np.abs(ib - mi) <= 0.14 * mi)) if ib.size else 1.0
            m_beat[idx] = float(np.percentile(beat_impact[bm], 70)) * (0.35 + 0.65 * steady) * t_groove

        v_sust = clean_midi[vm_sust]
        v_now = clean_midi[vm_now]
        voiced_sust = np.isfinite(v_sust)
        voiced_now = np.isfinite(v_now)
        vf_sust = float(np.mean(voiced_sust))
        vf_now = float(np.mean(voiced_now))

        if int(voiced_sust.sum()) >= 16 and int(voiced_now.sum()) >= 6:
            fl_vals = flow_st[vm_sust][voiced_sust]
            mean_fl = float(np.mean(fl_vals))
            glide_share_25 = float(np.mean(fl_vals >= 2.4))
            med_pd = float(np.median(phrase_dur[vm_sust][voiced_sust]))
            flow_raw = (
                0.45 * _alt_tab_sscale(mean_fl, 0.75, 3.60)
                + 0.35 * _alt_tab_sscale(glide_share_25, 0.10, 0.70)
                + 0.20 * _alt_tab_sscale(med_pd, 0.45, 1.35)
            )
            m_flow[idx] = flow_raw * _alt_tab_sscale(0.5 * vf_sust + 0.5 * vf_now, 0.30, 0.72)

            win_med_m = float(np.median(v_sust[voiced_sust]))
            soar_st = max(0.0, win_med_m - track_win_p50)
            m_soar[idx] = _alt_tab_sscale(soar_st, 0.4, 3.8) * _alt_tab_sscale(vf_sust, 0.35, 0.70)

        act_voc = em_sust & (voc_db >= max(-25.0, track_voc_p85 - 7.5))
        if int(act_voc.sum()) >= 10 and vf_now >= 0.22:
            p_med = float(np.percentile(proj_db[act_voc], 65))
            v_loud = _alt_tab_sscale(float(np.percentile(voc_db[act_voc], 75)), -24.5, -16.5)
            not_buried = _alt_tab_sscale(float(np.median(snr_db[act_voc])), -3.0, +4.0)
            m_proj[idx] = _alt_tab_sscale(p_med, -8.0, +0.5) * (0.35 + 0.65 * v_loud) * not_buried

        cur_mix = float(np.mean(mix_db[em_now]))
        cur_kick = float(np.percentile(kick_db[em_now], 80))
        pre_m = (t_env >= max(0.0, t - 5.0)) & (t_env < max(0.5, t - 0.5))
        if int(pre_m.sum()) >= 10:
            pre_mix_min = float(np.percentile(mix_db[pre_m], 20))
            pre_kick_min = float(np.percentile(kick_db[pre_m], 25))
        else:
            pre_mix_min, pre_kick_min = cur_mix, cur_kick
        mix_jump = max(0.0, cur_mix - pre_mix_min)
        kick_jump = max(0.0, cur_kick - pre_kick_min)
        fullness = _alt_tab_sscale(cur_mix, track_mix_p25, track_mix_p90)
        dyn_span = _alt_tab_sscale(track_mix_p90 - track_mix_p25, 3.8, 9.5)
        drop_shock = max(_alt_tab_sscale(mix_jump, 2.0, 8.5), _alt_tab_sscale(kick_jump, 5.0, 18.0) * fullness)
        m_drop[idx] = 0.35 * fullness * dyn_span + 0.65 * drop_shock * fullness

        v_ref = v_sust[voiced_sust] if int(voiced_sust.sum()) >= 8 else (all_voiced if all_voiced.size else np.array([60.0]))
        pct_c4 = float(np.mean(v_ref >= 59.5))
        p80_m = float(np.percentile(v_ref, 80))
        voc_pitch_ok = 0.55 * _alt_tab_sscale(pct_c4, 0.45, 0.80) + 0.45 * _alt_tab_sscale(p80_m, 61.5, 65.5)

        im = (t_ip >= max(0.0, t - 3.0)) & (t_ip < min(dur, t + 3.0))
        loc_ip = ip_hz[im][np.isfinite(ip_hz[im])] if im.any() else np.array([])
        med_hz = 0.5 * (float(np.median(loc_ip)) if len(loc_ip) >= 4 else global_ip_med) + 0.5 * global_ip_med
        if 315.0 <= med_hz <= 410.0:
            inst_ok = 1.0
        elif 235.0 <= med_hz < 315.0:
            inst_ok = (med_hz - 235.0) / 80.0
        elif 410.0 < med_hz <= 520.0:
            inst_ok = 1.0 - 0.45 * ((med_hz - 410.0) / 110.0)
        else:
            inst_ok = 0.05
        inst_ok = 0.65 * inst_ok + 0.35 * _alt_tab_sscale(global_ip_a3, 0.55, 0.88)

        far = np.abs(eval_times - t) >= 16.0
        hook_rec = _alt_tab_sscale(float(np.percentile(sim_mat[idx, far], 90)), 0.74, 0.95) if far.any() else 0.5
        m_found[idx] = (voc_pitch_ok * inst_ok) * (0.78 + 0.22 * hook_rec)

    gate = 0.12 + 0.88 * (m_found ** 1.15)
    sustained = 0.24 * m_beat + 0.26 * m_flow + 0.28 * m_proj + 0.22 * m_soar
    drop_boost = 0.34 * m_drop * (0.52 * m_beat + 0.28 * m_proj + 0.20 * m_flow)
    raw_salience = gate * (0.80 * sustained + drop_boost)
    sm_salience = uniform_filter1d(raw_salience, size=3, mode="nearest") if n_eval >= 3 else raw_salience

    # Calibrated logistic mapping (from 21-track LOOCV calibration): sigmoid(8.87 * salience - 3.01)
    def salience_to_prob(val: float) -> float:
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 8.87 * val - 3.01)))))

    prob_curve = [round(salience_to_prob(float(v)), 3) for v in sm_salience]

    order = np.argsort(sm_salience)[::-1]
    peaks: list[dict[str, object]] = []
    min_sep = 14.0
    for i in order:
        t = float(eval_times[i])
        if all(abs(t - float(p["time_s"])) >= min_sep for p in peaks):
            thr = 0.85 * float(sm_salience[i])
            l = int(i)
            while l > 0 and float(sm_salience[l - 1]) >= thr and (t - float(eval_times[l - 1])) <= 4.0:
                l -= 1
            r = int(i)
            while r + 1 < n_eval and float(sm_salience[r + 1]) >= thr and (float(eval_times[r + 1]) - t) <= 4.0:
                r += 1
            sal = float(sm_salience[i])
            drivers = sorted(
                [
                    ("Beat", float(m_beat[i])),
                    ("Flow", float(m_flow[i])),
                    ("Proj", float(m_proj[i])),
                    ("Soar", float(m_soar[i])),
                    ("Drop", float(m_drop[i])),
                ],
                key=lambda kv: kv[1],
                reverse=True,
            )
            peaks.append(
                {
                    "rank": len(peaks) + 1,
                    "time_s": round(t, 1),
                    "window_start_s": round(max(0.0, float(eval_times[l]) - 1.0), 1),
                    "window_end_s": round(min(dur, float(eval_times[r]) + 2.0), 1),
                    "confidence": round(salience_to_prob(sal), 3),
                    "salience": round(sal, 4),
                    "drivers": [drivers[0][0], drivers[1][0]],
                }
            )
            if len(peaks) == 3:
                break

    track_sal = float(np.mean([float(p["salience"]) for p in peaks])) if peaks else 0.0
    return {
        "version": 1,
        "method": "alt_tab_6metric_v1",
        "step_s": eval_step,
        "start_s": start_s,
        "track_confidence": round(salience_to_prob(track_sal), 3),
        "curve": prob_curve,
        "peaks": peaks,
    }


def ensure_alt_tab_predictions(
    track_id: str,
    audio_path: Path | None = None,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache alt_tab predictions from existing mix + stems + features if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    if isinstance(existing.get("alt_tab"), dict) and isinstance(existing["alt_tab"].get("peaks"), list):
        return existing
    if not (isinstance(existing.get("vocal_pitch"), dict) and isinstance(existing.get("beats"), dict)):
        return existing
    stems = get_stem_paths(track_id, stems_dir)
    if not (stems["vocals"].exists() and stems["instrumental"].exists()):
        return existing
    if audio_path is None:
        audio_path = DEFAULT_AUDIO_DIR / f"{track_id}.opus"
    if not audio_path.exists():
        return existing
    sr = 22050
    mix_mono = np.mean(_decode_audio_stereo(audio_path, sample_rate=sr), axis=0)
    voc_mono = np.mean(_decode_audio_stereo(stems["vocals"], sample_rate=sr), axis=0)
    inst_mono = np.mean(_decode_audio_stereo(stems["instrumental"], sample_rate=sr), axis=0)
    alt_tab = _extract_alt_tab_predictions(mix_mono, voc_mono, inst_mono, existing, sample_rate=sr)
    payload = {**existing, "alt_tab": alt_tab}
    _save_features_payload(payload, track_id, features_dir)
    return payload


def _extract_felt_beat_strength(
    audio: np.ndarray,
    beat_times: list[float],
    sample_rate: int = 16000,
) -> list[float]:
    """Score each neural beat (0..1) by how clearly a drum/percussive hit cuts through the mix."""
    if not beat_times:
        return []
    if audio.ndim == 2:
        mono = np.mean(audio, axis=0) if audio.shape[0] <= 2 else np.mean(audio, axis=1)
    else:
        mono = audio
    mono = np.asarray(mono, dtype=np.float32)
    if mono.size == 0:
        return [0.0] * len(beat_times)

    target_sr = 16000
    if sample_rate != target_sr:
        g = math.gcd(target_sr, sample_rate)
        sig = resample_poly(mono, target_sr // g, sample_rate // g).astype(np.float32, copy=False)
    else:
        sig = mono

    rms_all = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2) + 1e-12))
    sig = sig / max(rms_all, 1e-6) * 0.15

    hop = 256  # 16 ms frames
    freqs, times, Z = stft(sig, fs=target_sr, nperseg=512, noverlap=512 - hop)
    mag = np.abs(Z)
    if mag.shape[1] == 0:
        return [0.0] * len(beat_times)

    # Harmonic-Percussive separation: vertical spikes (drums/transients) vs horizontal chords
    H = median_filter(mag, size=(1, 13))
    P = median_filter(mag, size=(13, 1))
    mask_p = (P * P) / (H * H + P * P + 1e-12)
    P_mag = mag * mask_p
    H_mag = mag * (1.0 - mask_p)

    p_rms = np.sqrt(np.mean(P_mag * P_mag, axis=0))
    h_rms = np.sqrt(np.mean(H_mag * H_mag, axis=0))
    p_share = p_rms / (p_rms + h_rms + 1e-9)

    # Positive log-magnitude percussive onset flux in kick (40-180 Hz) and snap/snare (200-7500 Hz)
    lp = np.log1p(20.0 * P_mag)
    d_lp = np.maximum(0.0, np.diff(lp, axis=1, prepend=lp[:, :1]))
    kick_mask = (freqs >= 40.0) & (freqs <= 180.0)
    snap_mask = (freqs >= 200.0) & (freqs <= 7500.0)
    fl_kick = d_lp[kick_mask].mean(axis=0) if kick_mask.any() else np.zeros(len(times), dtype=np.float32)
    fl_snap = d_lp[snap_mask].mean(axis=0) if snap_mask.any() else np.zeros(len(times), dtype=np.float32)

    bt = np.asarray(beat_times, dtype=float)
    ibis = np.diff(bt) if len(bt) >= 2 else np.array([0.5])
    valid_ibis = ibis[(ibis >= 0.2) & (ibis <= 2.0)]
    med_ibi = float(np.median(valid_ibis)) if valid_ibis.size else 0.5
    pre_lookback = min(0.18, 0.35 * med_ibi)

    scores: list[float] = []
    for tc in bt:
        on = (times >= tc - 0.035) & (times <= tc + 0.050)
        if not on.any():
            scores.append(0.0)
            continue
        pre = (times >= tc - pre_lookback) & (times <= tc - 0.045)
        k_on = float(np.max(fl_kick[on]))
        s_on = float(np.max(fl_snap[on]))
        ps_on = float(np.max(p_share[on]))
        k_pre = float(np.median(fl_kick[pre])) if pre.any() else 0.0
        s_pre = float(np.median(fl_snap[pre])) if pre.any() else 0.0
        k_jump = max(0.0, k_on - 0.5 * k_pre)
        s_jump = max(0.0, s_on - 0.5 * s_pre)

        k_score = _alt_tab_sscale(k_jump, 0.14, 0.34)
        s_score = _alt_tab_sscale(s_jump, 0.015, 0.065)
        hit = max(k_score, s_score)
        drum_clarity = _alt_tab_sscale(ps_on, 0.36, 0.62)
        felt = hit * (0.20 + 0.80 * drum_clarity)
        scores.append(round(float(np.clip(felt, 0.0, 1.0)), 3))
    return scores


def ensure_felt_beats(
    track_id: str,
    audio_path: Path | None = None,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache per-beat felt_strength on existing beats if missing or upgradeable to instrumental."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    beats = existing.get("beats")
    if not isinstance(beats, dict) or not isinstance(beats.get("beat_times"), list):
        return existing

    inst_path = get_stem_paths(track_id, stems_dir)["instrumental"]
    has_inst = inst_path.exists() and inst_path.stat().st_size > 0
    existing_felt = beats.get("felt_strength")
    has_valid_felt = (
        isinstance(existing_felt, list)
        and len(existing_felt) == len(beats["beat_times"])
        and beats.get("felt_method") in ("hpss_kick_snap_v1", FELT_BEATS_DRUM_METHOD)
    )
    if has_valid_felt and (beats.get("felt_source") in ("drums", "instrumental") or not has_inst):
        return existing

    src_path: Path | None = inst_path if has_inst else audio_path
    src_label = "instrumental" if has_inst else "mix"
    if src_path is None:
        cand = DEFAULT_AUDIO_DIR / f"{track_id}.opus"
        if cand.exists():
            src_path = cand
    if src_path is None or not src_path.exists():
        return existing

    audio_16k = _decode_audio_stereo(src_path, sample_rate=16000)
    felt = _extract_felt_beat_strength(audio_16k, beats["beat_times"], sample_rate=16000)
    updated_beats = {
        **beats,
        "felt_method": "hpss_kick_snap_v1",
        "felt_source": src_label,
        "felt_strength": felt,
    }
    payload = {**existing, "beats": updated_beats}
    _save_features_payload(payload, track_id, features_dir)
    return payload


SECTION_METRICS_METHOD = "section_core_6metrics_v5"
SECTION_METRICS_WINDOW_S = 10.0
SECTION_METRICS_FIRST_CENTER_S = 5.0
FELT_BEATS_DRUM_METHOD = "drum_sharp_attack_16th_v3"
WHISPER_CLARITY_MODEL = "tiny.en"
_WHISPER_MODEL_CACHE: dict[str, object] = {}
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _get_whisper_model(model_name: str = WHISPER_CLARITY_MODEL):
    model = _WHISPER_MODEL_CACHE.get(model_name)
    if model is None:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _WHISPER_MODEL_CACHE[model_name] = model
    return model


def _extract_whisper_words(mix_mono: np.ndarray, sample_rate: int = 22050) -> list[tuple[float, float, float]]:
    """Run full-mix Whisper tiny.en and return [(start_s, end_s, word_prob), ...]."""
    if mix_mono.size < sample_rate:
        return []
    g = math.gcd(16000, sample_rate)
    audio_16k = resample_poly(mix_mono.astype(np.float32, copy=False), 16000 // g, sample_rate // g).astype(
        np.float32, copy=False
    )
    model = _get_whisper_model()
    segs, _ = model.transcribe(
        audio_16k,
        language="en",
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words: list[tuple[float, float, float]] = []
    for seg in segs:
        if seg.words:
            for w in seg.words:
                words.append((float(w.start), float(w.end), float(w.probability)))
    return words


def _midi_to_note_name(midi: float) -> str:
    r = int(math.floor(float(midi) + 0.5))
    octave = (r // 12) - 1
    return f"{_NOTE_NAMES[r % 12]}{octave}"


def _rms_envelope_fast(sig: np.ndarray, hop_s: float, win_s: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute a centered sliding RMS envelope at regular hop_s intervals."""
    n = len(sig)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    hop = max(1, int(round(hop_s * sr)))
    win = max(1, int(round(win_s * sr)))
    sq = sig.astype(np.float64) ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    centers = np.arange(0, n, hop)
    i0 = np.clip(centers - win // 2, 0, n)
    i1 = np.clip(i0 + win, 0, n)
    cnt = np.maximum(1, i1 - i0)
    env = np.sqrt((cs[i1] - cs[i0]) / cnt + 1e-12).astype(np.float32)
    return centers / float(sr), env


def _smooth_vocal_pitch_midi(midi_raw: np.ndarray, hop_s: float = 0.025) -> np.ndarray:
    """Smooth raw torchcrepe MIDI (~125-150 ms median + moving average) across contiguous voiced runs."""
    n = len(midi_raw)
    smoothed = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return smoothed
    # ~125-150 ms window in frames (5 frames @ 25ms = 125ms)
    win = max(3, int(round(0.135 / max(0.005, hop_s))))
    if win % 2 == 0:
        win += 1
    i = 0
    while i < n:
        if not math.isfinite(midi_raw[i]):
            i += 1
            continue
        j = i
        while j < n and math.isfinite(midi_raw[j]):
            j += 1
        seg = midi_raw[i:j]
        length = j - i
        if length >= win:
            med = median_filter(seg, size=win, mode="nearest")
            smoothed[i:j] = uniform_filter1d(med, size=win, mode="nearest")
        elif length >= 3:
            smoothed[i:j] = median_filter(seg, size=3, mode="nearest")
        else:
            smoothed[i:j] = seg
        i = j
    return smoothed


def _normalize_active_mix_gain(mix_mono: np.ndarray, sr: int = 22050) -> float:
    """Compute a single per-track gain scaling active mix loudness (>120 Hz RMS) to 0.15."""
    if mix_mono.size < 64:
        return 1.0
    sos_hp = butter(2, 120.0, btype="highpass", fs=sr, output="sos")
    mix_k = sosfiltfilt(sos_hp, mix_mono.astype(np.float64))
    _, mk_env = _rms_envelope_fast(mix_k, hop_s=0.05, win_s=0.4, sr=sr)
    if mk_env.size == 0:
        return 1.0
    max_env = float(np.max(mk_env))
    active = mk_env > (max_env * 0.1)
    ref_rms = (
        float(np.sqrt(np.mean(mk_env[active] ** 2)))
        if active.any()
        else float(np.sqrt(np.mean(mk_env ** 2)) + 1e-6)
    )
    return 0.15 / max(ref_rms, 1e-6)


def _extract_section_metrics(
    drums_mono: np.ndarray,
    vocals_mono: np.ndarray,
    non_drums_mono: np.ndarray,
    features: dict,
    sample_rate: int = 22050,
    window_s: float = SECTION_METRICS_WINDOW_S,
    first_center_s: float = SECTION_METRICS_FIRST_CENTER_S,
    whisper_words: list[tuple[float, float, float]] | None = None,
) -> tuple[dict[str, object], list[float] | None]:
    """Compute the 6 core human-perceptible section metrics (10s windows aligned with viewer grid)
    and upgraded sharp-attack per-beat felt_strength on the isolated drums stem.
    """
    sr = sample_rate
    n = min(len(drums_mono), len(vocals_mono), len(non_drums_mono))
    if n < sr:
        return (
            {
                "version": 1,
                "method": SECTION_METRICS_METHOD,
                "window_s": window_s,
                "first_center_s": first_center_s,
                "bpm": None,
                "subdivision": 4,
                "track_median_midi": None,
                "track_median_note": None,
                "audible_hit_times": [],
                "windows": [],
            },
            None,
        )

    drums_mono = np.asarray(drums_mono[:n], dtype=np.float32)
    vocals_mono = np.asarray(vocals_mono[:n], dtype=np.float32)
    non_drums_mono = np.asarray(non_drums_mono[:n], dtype=np.float32)
    mix_mono = drums_mono + non_drums_mono
    dur = float(features.get("duration_s") or (n / sr))
    audio_dur = n / float(sr)

    # --- Metric 6: Lyric Intelligibility / Vocal Clarity (full-mix Whisper tiny.en) ---
    if whisper_words is None:
        try:
            whisper_words = _extract_whisper_words(mix_mono, sample_rate=sr)
        except Exception:
            whisper_words = []

    # Normalize overall active mix loudness and apply identical gain scale to all stems
    gain = _normalize_active_mix_gain(mix_mono, sr=sr)
    drums_n = drums_mono * gain
    vocals_n = vocals_mono * gain
    non_drums_n = non_drums_mono * gain

    # --- Metric 1: Audible Beat Presence (16th-Note Sharp-Attack Gate) ---
    hop_s = 0.005  # 5 ms envelope grid (200 Hz)
    sos_low = butter(4, [40.0, 170.0], btype="bandpass", fs=sr, output="sos")
    sos_snap = butter(4, [200.0, 4500.0], btype="bandpass", fs=sr, output="sos")

    t_env, low_env = _rms_envelope_fast(sosfiltfilt(sos_low, drums_n.astype(np.float64)), hop_s, 0.025, sr)
    _, snap_env = _rms_envelope_fast(sosfiltfilt(sos_snap, drums_n.astype(np.float64)), hop_s, 0.015, sr)
    _, nd_env = _rms_envelope_fast(non_drums_n, hop_s, 0.100, sr)

    low_db = 20.0 * np.log10(low_env + 1e-6)
    snap_db = 20.0 * np.log10(snap_env + 1e-6)
    nd_db = 20.0 * np.log10(nd_env + 1e-6)

    beats = features.get("beats") if isinstance(features.get("beats"), dict) else {}
    beat_times_list = beats.get("beat_times") if isinstance(beats.get("beat_times"), list) else []
    bt = np.array(beat_times_list, dtype=np.float64)
    raw_bpm = beats.get("bpm")
    bpm = float(raw_bpm) if raw_bpm is not None and math.isfinite(float(raw_bpm)) and float(raw_bpm) > 0 else None

    ibis = np.diff(bt) if len(bt) >= 2 else np.array([60.0 / (bpm or 110.0)])
    valid_ibis = ibis[(ibis >= 0.2) & (ibis <= 2.0)]
    med_ibi = float(np.median(valid_ibis)) if valid_ibis.size > 0 else (60.0 / (bpm or 110.0))
    if bpm is None:
        bpm = round(60.0 / max(0.2, med_ibi), 1)

    # Double-time edge case: if beat tracker locked onto BPM >= 140, subdivide by 2 instead of 4
    subdiv = 2 if bpm >= 140.0 else 4
    slot_step = med_ibi / float(subdiv)

    slots: list[float] = []
    if len(bt) >= 2:
        t = float(bt[0]) - slot_step
        pre: list[float] = []
        while t >= 0.0:
            pre.append(t)
            t -= slot_step
        slots.extend(reversed(pre))
        for i in range(len(bt) - 1):
            ibi = float(bt[i + 1] - bt[i])
            if 0.2 <= ibi <= max(2.0, 1.8 * med_ibi):
                for k in range(subdiv):
                    slots.append(float(bt[i]) + k * (ibi / float(subdiv)))
            else:
                t = float(bt[i])
                while t < float(bt[i + 1]) - 0.5 * slot_step:
                    slots.append(t)
                    t += slot_step
        t = float(bt[-1])
        while t <= audio_dur:
            slots.append(t)
            t += slot_step
    else:
        slots = [float(x) for x in np.arange(0.0, audio_dur, slot_step)]

    def _score_slot_at(t_center: float, half_w: float) -> tuple[float, float]:
        """Evaluate low punch (40-170Hz) and mid/high snap (200-4500Hz) around t_center.
        Returns (clarity_score_0_to_1, peak_time_s) where passing hits score >= 0.55.
        """
        i0 = int(np.searchsorted(t_env, t_center - half_w, side="left"))
        i1 = int(np.searchsorted(t_env, t_center + half_w, side="right"))
        if i1 <= i0:
            return 0.0, t_center
        best_clarity = 0.0
        best_t = t_center
        for band_db in (low_db, snap_db):
            rel_idx = int(np.argmax(band_db[i0:i1]))
            p_idx = i0 + rel_idx
            p_db = float(band_db[p_idx])
            if p_db < -38.0:  # Noise floor gate (ignores silent tape hiss / residual bleed)
                continue
            pre_a = max(0, p_idx - 7)  # ~35 ms prior
            pre_b = max(0, p_idx - 1)  # ~5 ms prior
            if pre_b <= pre_a:
                continue
            pre_db = float(np.min(band_db[pre_a:pre_b]))
            attack_db = p_db - pre_db
            bg_db = float(nd_db[p_idx])
            margin_db = p_db - bg_db
            # Two gates: >= 4.5 dB sharp attack within ~30 ms AND >= -12 dB vs simultaneous non-drum mix
            if attack_db >= 4.5 and margin_db >= -12.0:
                atk_norm = min(1.0, max(0.0, (attack_db - 4.5) / 7.5))
                mrg_norm = min(1.0, max(0.0, (margin_db - (-12.0)) / 10.0))
                clarity = 0.55 + 0.45 * (0.65 * atk_norm + 0.35 * mrg_norm)
                if clarity > best_clarity:
                    best_clarity = clarity
                    best_t = float(t_env[p_idx])
        return best_clarity, best_t

    half_win = min(0.050, 0.45 * slot_step)
    min_refractory = max(0.055, 0.55 * slot_step)
    hits: list[tuple[float, float]] = []
    for ts in slots:
        clarity, hit_t = _score_slot_at(ts, half_win)
        if clarity > 0.0:
            if hits and (hit_t - hits[-1][0]) < min_refractory:
                if clarity > hits[-1][1]:
                    hits[-1] = (hit_t, clarity)
            else:
                hits.append((hit_t, clarity))

    # Upgrade per-beat felt_strength for neural beat markers using the same sharp-attack + mix-audibility gate
    upgraded_felt: list[float] | None = None
    if len(bt) > 0:
        upgraded_felt = []
        beat_half_w = min(0.055, 0.45 * med_ibi)
        for t_beat in bt:
            clarity, _ = _score_slot_at(float(t_beat), beat_half_w)
            upgraded_felt.append(round(float(clarity), 3))

    # --- Metric 2: Vocal Tone Energy / Projection (Unified Ring vs Mumble & Breathiness) ---
    freqs, t_stft, Z = stft(vocals_n, fs=sr, nperseg=1024, noverlap=512)
    pwr = np.abs(Z) ** 2
    hum_mask = (freqs >= 130.0) & (freqs <= 800.0)
    pres_mask = (freqs >= 1500.0) & (freqs <= 4500.0)
    air_mask = (freqs >= 5200.0) & (freqs <= 8000.0)
    p_hum = pwr[hum_mask, :].sum(axis=0)
    p_pres = pwr[pres_mask, :].sum(axis=0)
    p_air = pwr[air_mask, :].sum(axis=0)
    frame_voc_pwr = pwr.sum(axis=0)
    peak_voc_pwr = float(np.max(frame_voc_pwr)) if frame_voc_pwr.size > 0 else 0.0
    voc_pwr_floor = max(1e-10, peak_voc_pwr * (10.0 ** (-4.0)))  # -40 dB below vocal peak

    # --- Metrics 3 & 4: Smoothed Vocal Pitch Floor & Singer-Relative Register Lift ---
    vp = features.get("vocal_pitch") if isinstance(features.get("vocal_pitch"), dict) else {}
    hop_vp = float(vp.get("hop_s", 0.025))
    midi_raw = np.array(
        [np.nan if x is None else float(x) for x in (vp.get("midi") or [])],
        dtype=np.float64,
    )
    t_vp = np.arange(len(midi_raw), dtype=np.float64) * hop_vp
    sm_midi = _smooth_vocal_pitch_midi(midi_raw, hop_s=hop_vp)

    # --- Metric 5: Vocal Syllabic Pace (4-8 Hz envelope modulation share in 300-2500 Hz) ---
    sos_pace = butter(4, [300.0, 2500.0], btype="bandpass", fs=sr, output="sos")
    voc_pace_sig = sosfiltfilt(sos_pace, vocals_n.astype(np.float64))
    t_pace, voc_pace_env = _rms_envelope_fast(voc_pace_sig, hop_s=0.010, win_s=0.050, sr=sr)
    pace_dt = float(t_pace[1] - t_pace[0]) if len(t_pace) >= 2 else 0.010

    all_voiced = sm_midi[np.isfinite(sm_midi)]
    track_median_midi = float(np.median(all_voiced)) if all_voiced.size > 0 else None

    if len(t_vp) > 0 and len(t_stft) > 0:
        vp_voiced_stft = np.interp(t_stft, t_vp, np.isfinite(sm_midi).astype(np.float64)) >= 0.5
    else:
        vp_voiced_stft = np.zeros(len(t_stft), dtype=bool)
    active_voc_stft = vp_voiced_stft & (frame_voc_pwr > voc_pwr_floor)

    # Build window grid aligned identically with viewer's 10s section grid (centers at 5, 15, 25, ...)
    centers: list[float] = []
    if dur <= first_center_s:
        centers.append(round(dur / 2.0, 3))
    else:
        tc = first_center_s
        while tc < dur:
            centers.append(round(tc, 3))
            tc += window_s

    hit_times_arr = np.array([h[0] for h in hits], dtype=np.float64)
    hit_clar_arr = np.array([h[1] for h in hits], dtype=np.float64)

    windows_out: list[dict[str, object]] = []
    n_win = len(centers)
    half_step = window_s / 2.0
    for idx, tc in enumerate(centers):
        ws = 0.0 if idx == 0 else max(0.0, tc - half_step)
        we = dur if idx == n_win - 1 else min(dur, tc + half_step)
        wdur = max(0.1, we - ws)

        # Metric 1 window score: combines attack clarity + continuity across window + steady hit rate
        in_win = (hit_times_arr >= ws) & (hit_times_arr < we) if hit_times_arr.size > 0 else np.zeros(0, dtype=bool)
        w_hit_times = hit_times_arr[in_win]
        w_hit_clars = hit_clar_arr[in_win]
        hit_count = int(w_hit_times.size)
        hits_per_s = hit_count / wdur

        n_sub = max(1, int(round(wdur / 2.0)))
        sub_edges = np.linspace(ws, we, n_sub + 1)
        filled_subs = 0
        if hit_count > 0:
            for k in range(n_sub):
                if np.any((w_hit_times >= sub_edges[k]) & (w_hit_times < sub_edges[k + 1])):
                    filled_subs += 1
        continuity = filled_subs / float(n_sub)
        beat_eff = hits_per_s * continuity
        beat_score = float(np.clip((beat_eff - 0.5) / (2.0 - 0.5), 0.0, 1.0))

        # Vocal activity check for Metrics 2, 3, 4, 5
        vm = (t_vp >= ws) & (t_vp < we) & np.isfinite(sm_midi) if len(t_vp) > 0 else np.zeros(0, dtype=bool)
        voiced_frames = int(vm.sum())
        voiced_s = voiced_frames * hop_vp
        voiced_ratio = min(1.0, voiced_s / wdur)
        min_voiced_s = min(1.0, 0.25 * wdur)
        is_voiced = voiced_s >= min_voiced_s and track_median_midi is not None

        if is_voiced:
            med_midi = float(np.median(sm_midi[vm]))
            # Metric 3: Fixed Vocal Pitch Floor (linear A#3 58.0 -> F#4 66.0, clamped)
            pitch_floor_score = float(np.clip((med_midi - 58.0) / (66.0 - 58.0), 0.0, 1.0))
            # Metric 4: Singer-Relative Register Lift (linear -1.0 st -> +3.0 st, clamped)
            lift_st = med_midi - float(track_median_midi)
            register_lift_score = float(np.clip((lift_st - (-1.0)) / (3.0 - (-1.0)), 0.0, 1.0))

            # Metric 2: Vocal Tone Energy / Projection (Presence / (BaseHum + Presence + 2.5 * Air), linear 5% -> 30%)
            sm = (t_stft >= ws) & (t_stft < we) & active_voc_stft
            if int(sm.sum()) >= 5:
                hum_p = float(np.mean(p_hum[sm]))
                pres_p = float(np.mean(p_pres[sm]))
                air_p = float(np.mean(p_air[sm]))
                presence_share = pres_p / (hum_p + pres_p + 2.5 * air_p + 1e-12)
                tone_score = float(np.clip((presence_share - 0.05) / (0.30 - 0.05), 0.0, 1.0))
            else:
                presence_share = 0.0
                tone_score = 0.0

            # Metric 5: Vocal Syllabic Pace (4-8 Hz / 0.5-20 Hz modulation share, linear 5% -> 20%)
            p0 = int(np.searchsorted(t_pace, ws, side="left"))
            p1 = int(np.searchsorted(t_pace, we, side="left"))
            ew = voc_pace_env[p0:p1]
            if len(ew) >= 64:
                ew_mean = float(np.mean(ew))
                if ew_mean > 1e-9:
                    env_ac = (ew.astype(np.float64) / ew_mean) - 1.0
                    spec = np.abs(np.fft.rfft(env_ac * np.hanning(len(env_ac)))) ** 2
                    mf = np.fft.rfftfreq(len(env_ac), d=pace_dt)
                    e_tot = float(spec[(mf >= 0.5) & (mf <= 20.0)].sum())
                    if e_tot > 1e-12:
                        mod48_share = float(spec[(mf >= 4.0) & (mf <= 8.0)].sum()) / e_tot
                    else:
                        mod48_share = 0.0
                else:
                    mod48_share = 0.0
            else:
                mod48_share = 0.0
            pace_score = float(np.clip((mod48_share - 0.05) / (0.20 - 0.05), 0.0, 1.0))

            # Metric 6: Vocal Clarity (full-mix Whisper tiny.en word prob * rate gate, linear 0.40 -> 0.85)
            win_dur = max(1.0, we - ws)
            sw_words = [w for w in whisper_words if ws <= w[0] < we]
            clarity_prob = float(np.mean([w[2] for w in sw_words])) if sw_words else 0.0
            clarity_wps = len(sw_words) / win_dur
            clarity_raw = clarity_prob * min(1.0, clarity_wps / 1.5)
            clarity_score = float(np.clip((clarity_raw - 0.40) / (0.85 - 0.40), 0.0, 1.0))

            windows_out.append(
                {
                    "index": idx,
                    "time_s": round(tc, 3),
                    "start_s": round(ws, 3),
                    "end_s": round(we, 3),
                    "is_voiced": True,
                    "voiced_ratio": round(voiced_ratio, 3),
                    "beat_presence": round(beat_score, 3),
                    "vocal_tone": round(tone_score, 3),
                    "vocal_pitch_floor": round(pitch_floor_score, 3),
                    "vocal_register_lift": round(register_lift_score, 3),
                    "vocal_pace": round(pace_score, 3),
                    "vocal_clarity": round(clarity_score, 3),
                    "raw": {
                        "beat_hits_per_s": round(hits_per_s, 2),
                        "beat_continuity": round(continuity, 3),
                        "beat_hits_count": hit_count,
                        "vocal_presence_pct": round(presence_share * 100.0, 1),
                        "vocal_median_midi": round(med_midi, 1),
                        "vocal_median_note": _midi_to_note_name(med_midi),
                        "vocal_lift_st": round(lift_st, 2),
                        "vocal_mod48_pct": round(mod48_share * 100.0, 1),
                        "vocal_clarity_raw": round(clarity_raw, 3),
                        "vocal_clarity_prob": round(clarity_prob, 3),
                        "vocal_clarity_wps": round(clarity_wps, 2),
                    },
                }
            )
        else:
            windows_out.append(
                {
                    "index": idx,
                    "time_s": round(tc, 3),
                    "start_s": round(ws, 3),
                    "end_s": round(we, 3),
                    "is_voiced": False,
                    "voiced_ratio": round(voiced_ratio, 3),
                    "beat_presence": round(beat_score, 3),
                    "vocal_tone": None,
                    "vocal_pitch_floor": None,
                    "vocal_register_lift": None,
                    "vocal_pace": None,
                    "vocal_clarity": None,
                    "raw": {
                        "beat_hits_per_s": round(hits_per_s, 2),
                        "beat_continuity": round(continuity, 3),
                        "beat_hits_count": hit_count,
                        "vocal_presence_pct": None,
                        "vocal_median_midi": None,
                        "vocal_median_note": None,
                        "vocal_lift_st": None,
                        "vocal_mod48_pct": None,
                        "vocal_clarity_raw": None,
                        "vocal_clarity_prob": None,
                        "vocal_clarity_wps": None,
                    },
                }
            )

    section_metrics_payload: dict[str, object] = {
        "version": 1,
        "method": SECTION_METRICS_METHOD,
        "window_s": window_s,
        "first_center_s": first_center_s,
        "bpm": round(bpm, 1) if bpm is not None else None,
        "subdivision": subdiv,
        "track_median_midi": round(track_median_midi, 2) if track_median_midi is not None else None,
        "track_median_note": _midi_to_note_name(track_median_midi) if track_median_midi is not None else None,
        "audible_hit_times": [round(float(t), 3) for t, _ in hits],
        "windows": windows_out,
    }
    return section_metrics_payload, upgraded_felt


def ensure_section_metrics(
    track_id: str,
    audio_path: Path | None = None,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache 5 core section metrics (and upgraded drum felt beats) if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    sm = existing.get("section_metrics")
    beats = existing.get("beats") if isinstance(existing.get("beats"), dict) else None
    has_sm = (
        isinstance(sm, dict)
        and sm.get("method") == SECTION_METRICS_METHOD
        and isinstance(sm.get("windows"), list)
        and len(sm["windows"]) > 0
    )
    has_upgraded_felt = (
        beats is None
        or (
            isinstance(beats.get("felt_strength"), list)
            and len(beats.get("felt_strength") or []) == len(beats.get("beat_times") or [])
            and beats.get("felt_method") == FELT_BEATS_DRUM_METHOD
        )
    )
    if has_sm and has_upgraded_felt:
        return existing

    if not (isinstance(existing.get("vocal_pitch"), dict) and isinstance(beats, dict)):
        return existing

    stems = get_stem_paths(track_id, stems_dir)
    required = ("drums", "vocals")
    if not all(stems[s].exists() and stems[s].stat().st_size > 0 for s in required):
        return existing

    sr = 22050
    drums_mono = _decode_audio_mono(stems["drums"], sample_rate=sr)
    vocals_mono = _decode_audio_mono(stems["vocals"], sample_rate=sr)

    # Reconstruct phase-exact non-drum mix by summing isolated non-drum stems when available
    other_stems = ("bass", "guitar", "piano", "other")
    if all(stems[s].exists() and stems[s].stat().st_size > 0 for s in other_stems):
        parts = [vocals_mono] + [_decode_audio_mono(stems[s], sample_rate=sr) for s in other_stems]
        m = min(len(drums_mono), *(len(p) for p in parts))
        drums_mono = drums_mono[:m]
        vocals_mono = vocals_mono[:m]
        non_drums_mono = np.zeros(m, dtype=np.float32)
        for p in parts:
            non_drums_mono += p[:m]
    else:
        src_path = audio_path
        if src_path is None:
            cand = DEFAULT_AUDIO_DIR / f"{track_id}.opus"
            if cand.exists():
                src_path = cand
        if src_path is not None and src_path.exists():
            mix_mono = _decode_audio_mono(src_path, sample_rate=sr)
            m = min(len(drums_mono), len(vocals_mono), len(mix_mono))
            drums_mono = drums_mono[:m]
            vocals_mono = vocals_mono[:m]
            non_drums_mono = mix_mono[:m] - drums_mono
        else:
            return existing

    section_metrics, upgraded_felt = _extract_section_metrics(
        drums_mono=drums_mono,
        vocals_mono=vocals_mono,
        non_drums_mono=non_drums_mono,
        features=existing,
        sample_rate=sr,
    )
    payload = {**existing, "section_metrics": section_metrics}
    if upgraded_felt is not None and isinstance(beats, dict) and len(upgraded_felt) == len(beats.get("beat_times") or []):
        payload["beats"] = {
            **beats,
            "felt_method": FELT_BEATS_DRUM_METHOD,
            "felt_source": "drums",
            "felt_strength": upgraded_felt,
        }
    _save_features_payload(payload, track_id, features_dir)
    return payload


DRUM_PATTERN_METHOD = "drum_combo_abc_v3"
CHORD_FLOW_METHOD = "nondrum_chord_flow_v1"
VOCAL_CONTOUR_METHOD = "vocal_contour_v3"
_PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FIFTHS_ORDER = (0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5)


def _extract_drum_patterns(
    drums_mono: np.ndarray,
    non_drum_mono: np.ndarray,
    sample_rate: int = 16000,
) -> dict[str, object]:
    """Detect rhythmic drum/percussion hit moments (quarter/eighth scale) and group
    repeating combo sounds (e.g. kick alone vs kick+hi-hat) into Beat A / B / C.
    """
    n = min(len(drums_mono), len(non_drum_mono))
    empty: dict[str, object] = {
        "method": DRUM_PATTERN_METHOD,
        "hit_count": 0,
        "median_spacing_ms": None,
        "approx_bpm": None,
        "groups": [],
        "hits": [],
    }
    if n < sample_rate:
        return empty

    drums = np.asarray(drums_mono[:n], dtype=np.float32)
    nd = np.asarray(non_drum_mono[:n], dtype=np.float32)
    mix = drums + nd
    gain = _normalize_active_mix_gain(mix, sr=sample_rate)
    drums = drums * gain
    nd = nd * gain

    nperseg = 512
    noverlap = 352  # 160-sample hop = 10 ms (100 Hz)
    hop = nperseg - noverlap
    freqs, t_arr, Z = stft(
        drums,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Z).astype(np.float32)
    n_frames = mag.shape[1]
    if n_frames < 10:
        return empty

    # 100 Hz RMS envelopes in dB relative to normalized mix RMS (0.1 -> 0 dB)
    def _rms_db(sig: np.ndarray, win_s: float) -> np.ndarray:
        win = max(1, int(round(win_s * sample_rate)))
        half = win // 2
        sq = sig.astype(np.float64) ** 2
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        centers = np.arange(n_frames, dtype=np.int64) * hop
        i0 = np.clip(centers - half, 0, len(sig))
        i1 = np.clip(centers + half, 0, len(sig))
        denom = np.maximum(1, i1 - i0)
        rms = np.sqrt((cs[i1] - cs[i0]) / denom + 1e-12)
        return (20.0 * np.log10(rms / 0.1 + 1e-6)).astype(np.float64)

    drum_db = _rms_db(drums, 0.015)
    nd_db = _rms_db(nd, 0.100)

    c0 = int(0.05 * n_frames)
    c1 = max(c0 + 1, int(0.95 * n_frames))
    if float(np.percentile(drum_db[c0:c1], 95)) < -28.0:
        return empty

    # 12 log-spaced perceptual frequency bands (40–7500 Hz) calibrated to dB relative to
    # active mix RMS (0.1 -> 0 dB). Checking attack jump in the BEST band equally catches
    # narrow-band claps, snaps, rimshots, woodblocks, hi-hats, and deep 808 kicks.
    pwr = (mag.astype(np.float64)) ** 2
    tot_stft_p = pwr.sum(axis=0)
    cal = (float(np.mean(drums.astype(np.float64) ** 2)) + 1e-12) / (float(np.mean(tot_stft_p)) + 1e-12)
    pwr_cal = pwr * cal

    det_edges = np.geomspace(40.0, 7500.0, 13)
    band_db = np.zeros((12, n_frames), dtype=np.float64)
    for bi in range(12):
        bm = (freqs >= det_edges[bi]) & (freqs < det_edges[bi + 1])
        if not np.any(bm):
            bm = np.zeros(len(freqs), dtype=bool)
            bm[int(np.argmin(np.abs(freqs - math.sqrt(float(det_edges[bi] * det_edges[bi + 1])))))] = True
        bp = pwr_cal[bm].sum(axis=0)
        band_db[bi] = 10.0 * np.log10(bp / (0.1 ** 2) + 1e-8)

    prev_min = np.empty_like(band_db)
    for k in range(n_frames):
        pa = max(0, k - 3)  # 30 ms prior
        prev_min[:, k] = band_db[:, pa:k].min(axis=1) if k > pa else band_db[:, k]
    atk_db = np.maximum(0.0, band_db - prev_min)
    band_aud = (band_db >= -36.0) & (band_db >= (nd_db[None, :] - 24.0))
    best_atk = np.where(band_aud, atk_db, 0.0).max(axis=0)

    # Local 0.8s baseline subtraction keeps quiet-verse percussion visible while rejecting steady noise
    loc_med = median_filter(best_atk, size=81, mode="nearest")
    onset_curve = np.maximum(0.0, best_atk - loc_med)

    raw_peaks, _ = find_peaks(onset_curve, distance=9, height=5.5, prominence=3.5)

    # Physical audibility check: hit must be genuinely audible above floor & simultaneous non-drum mix
    kept_peaks: list[int] = []
    rel_dbs: list[float] = []
    for p in raw_peaks:
        pi = int(p)
        d_val = float(drum_db[pi])
        rel_db = d_val - float(nd_db[pi])
        if d_val >= -26.0 and rel_db >= -18.0:
            kept_peaks.append(pi)
            rel_dbs.append(rel_db)

    n_hits = len(kept_peaks)
    if n_hits == 0:
        return empty

    # Build 16 log-spaced band fingerprints (60 ms post-onset window)
    edges = np.geomspace(40.0, 7500.0, 17)
    b_mat = np.zeros((16, len(freqs)), dtype=np.float64)
    b_centers = np.zeros(16, dtype=np.float64)
    for bi in range(16):
        b_centers[bi] = math.sqrt(float(edges[bi] * edges[bi + 1]))
        m = (freqs >= edges[bi]) & (freqs < edges[bi + 1])
        if not np.any(m):
            b_mat[bi, int(np.argmin(np.abs(freqs - b_centers[bi])))] = 1.0
        else:
            b_mat[bi, m] = 1.0 / float(np.sum(m))

    fps = np.zeros((n_hits, 16), dtype=np.float64)
    centers_hz = np.zeros(n_hits, dtype=np.float64)
    for idx, pi in enumerate(kept_peaks):
        w = mag[:, pi : min(n_frames, pi + 6)].mean(axis=1).astype(np.float64)
        raw_b = b_mat @ w
        b_sum = float(np.sum(raw_b))
        centers_hz[idx] = float(np.dot(raw_b, b_centers) / (b_sum + 1e-12))
        b16 = np.log1p(20.0 * raw_b)
        fps[idx] = b16 / (float(np.linalg.norm(b16)) + 1e-9)

    # Mean-center fingerprints so combo sounds contrast sharply, then pick k=1/2/3 adaptively.
    # Always emit EVERY detected hit — ungrouped or outlier hits get grey group "U".
    fc = fps - fps.mean(axis=0, keepdims=True)
    fc = fc / (np.linalg.norm(fc, axis=1, keepdims=True) + 1e-9)
    if n_hits < 6:
        raw_labels = np.zeros(n_hits, dtype=np.int32)
        k_chosen = 1
    else:
        sim_mat = fc @ fc.T
        eye = np.eye(n_hits, dtype=bool)
        min_cluster = max(3, int(0.06 * n_hits))

        def _try_k(k: int) -> tuple[np.ndarray, float, bool]:
            np.random.seed(0)
            _, lbls = kmeans2(fc, k, minit="++", iter=30)
            lbls = lbls.astype(np.int32)
            counts = [int(np.sum(lbls == c)) for c in range(k)]
            if min(counts) < min_cluster:
                return lbls, -1.0, False
            same_m = (lbls[:, None] == lbls[None, :]) & (~eye)
            diff_m = lbls[:, None] != lbls[None, :]
            if not np.any(same_m) or not np.any(diff_m):
                return lbls, -1.0, False
            sep = float(np.mean(sim_mat[same_m]) - np.mean(sim_mat[diff_m]))
            return lbls, sep, True

        lbl2, sep2, ok2 = _try_k(2)
        lbl3, sep3, ok3 = _try_k(3)
        if ok3 and sep3 >= 0.45 and sep3 >= (sep2 - 0.12 if ok2 else -1.0):
            raw_labels = lbl3
            k_chosen = 3
        elif ok2 and sep2 >= 0.35:
            raw_labels = lbl2
            k_chosen = 2
        else:
            raw_labels = np.zeros(n_hits, dtype=np.int32)
            k_chosen = 1

    def _fmt_hz(hz: float) -> str:
        if hz >= 1000.0:
            return f"{hz / 1000.0:.1f} kHz"
        return f"{int(round(hz))} Hz"

    rel_arr = np.array(rel_dbs, dtype=np.float64)
    hit_g_codes: list[str] = ["U"] * n_hits
    groups_out: list[dict[str, object]] = []

    if k_chosen == 1:
        med_hz_all = float(np.median(centers_hz))
        groups_out.append({
            "id": "U",
            "tag": f"Ungrouped · {_fmt_hz(med_hz_all)}",
            "count": n_hits,
            "mean_db": round(float(np.mean(rel_arr)), 1),
            "center_hz": int(round(med_hz_all)),
        })
    else:
        # Order groups from lowest to highest median center_hz so tags are always unique
        group_order = sorted(
            range(k_chosen),
            key=lambda c: float(np.median(centers_hz[raw_labels == c])) if np.any(raw_labels == c) else 0.0,
        )
        id_letters = ("A", "B", "C")
        rank_names = ("Lowest", "Mid", "Highest") if k_chosen == 3 else ("Lower", "Higher")
        centroids: dict[int, np.ndarray] = {}
        for c in group_order:
            mc = raw_labels == c
            ctr = fc[mc].mean(axis=0)
            centroids[c] = ctr / (float(np.linalg.norm(ctr)) + 1e-9)

        remap = {c: id_letters[i] for i, c in enumerate(group_order)}
        for idx in range(n_hits):
            c = int(raw_labels[idx])
            cos_to_ctr = float(np.dot(fc[idx], centroids[c]))
            hit_g_codes[idx] = remap[c] if cos_to_ctr >= 0.10 else "U"

        for i, c in enumerate(group_order):
            gid = id_letters[i]
            g_idxs = [idx for idx in range(n_hits) if hit_g_codes[idx] == gid]
            if not g_idxs:
                continue
            med_hz = float(np.median(centers_hz[g_idxs]))
            groups_out.append({
                "id": gid,
                "tag": f"{rank_names[i]} · {_fmt_hz(med_hz)}",
                "count": len(g_idxs),
                "mean_db": round(float(np.mean(rel_arr[g_idxs])), 1),
                "center_hz": int(round(med_hz)),
            })

        u_idxs = [idx for idx in range(n_hits) if hit_g_codes[idx] == "U"]
        if u_idxs:
            med_hz_u = float(np.median(centers_hz[u_idxs]))
            groups_out.append({
                "id": "U",
                "tag": f"Ungrouped · {_fmt_hz(med_hz_u)}",
                "count": len(u_idxs),
                "mean_db": round(float(np.mean(rel_arr[u_idxs])), 1),
                "center_hz": int(round(med_hz_u)),
            })

    hits_out: list[dict[str, object]] = []
    hit_times: list[float] = []
    for idx, pi in enumerate(kept_peaks):
        t_s = float(t_arr[pi])
        hit_times.append(t_s)
        r_db = float(rel_arr[idx])
        v_norm = float(np.clip(0.20 + 0.80 * ((r_db - (-18.0)) / (4.0 - (-18.0))), 0.20, 1.00))
        hits_out.append({
            "t": round(t_s, 3),
            "g": hit_g_codes[idx],
            "v": round(v_norm, 2),
            "db": round(r_db, 1),
        })

    median_spacing_ms: int | None = None
    approx_bpm: float | None = None
    if len(hit_times) >= 2:
        dts = np.diff(np.array(hit_times, dtype=np.float64))
        valid_dts = dts[(dts >= 0.08) & (dts < 1.50)]
        if valid_dts.size > 0:
            med_s = float(np.median(valid_dts))
            median_spacing_ms = int(round(med_s * 1000.0))
            approx_bpm = round(60.0 / med_s, 1)

    return {
        "method": DRUM_PATTERN_METHOD,
        "hit_count": len(hits_out),
        "median_spacing_ms": median_spacing_ms,
        "approx_bpm": approx_bpm,
        "groups": groups_out,
        "hits": hits_out,
    }


def ensure_drum_patterns(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache beat-agnostic drum combo pattern (Beat A / B / C) if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    dp = existing.get("drum_patterns")
    if isinstance(dp, dict) and dp.get("method") == DRUM_PATTERN_METHOD and isinstance(dp.get("hits"), list):
        return existing

    stems = get_stem_paths(track_id, stems_dir)
    if not (stems["drums"].exists() and stems["drums"].stat().st_size > 0):
        return existing
    if not (stems["instrumental"].exists() and stems["instrumental"].stat().st_size > 0):
        return existing

    sr = 16000
    drums_mono = _decode_audio_mono(stems["drums"], sample_rate=sr)
    inst_mono = _decode_audio_mono(stems["instrumental"], sample_rate=sr)
    has_voc = stems["vocals"].exists() and stems["vocals"].stat().st_size > 0
    voc_mono = _decode_audio_mono(stems["vocals"], sample_rate=sr) if has_voc else np.zeros_like(drums_mono)
    m = min(len(drums_mono), len(inst_mono), len(voc_mono))
    non_drum_mono = (inst_mono[:m] - drums_mono[:m] + voc_mono[:m]).astype(np.float32)

    drum_patterns = _extract_drum_patterns(drums_mono[:m], non_drum_mono, sample_rate=sr)
    payload = {**existing, "drum_patterns": drum_patterns}
    _save_features_payload(payload, track_id, features_dir)
    return payload


def _extract_chord_flow(
    non_drum_mono: np.ndarray,
    sample_rate: int = 16000,
    step_s: float = 0.5,
) -> dict[str, object]:
    """Extract 0.5s non-drum chord fullness, circle-of-fifths color hue, active notes,
    and chord-change timestamps for the track annotator.
    """
    n = len(non_drum_mono)
    empty: dict[str, object] = {
        "method": CHORD_FLOW_METHOD,
        "step_s": step_s,
        "avg_fullness": 0.0,
        "changes_per_min": 0.0,
        "variety_pct": 0.0,
        "bins": [],
        "changes": [],
    }
    if n < sample_rate:
        return empty

    nd = np.asarray(non_drum_mono, dtype=np.float32)
    nperseg = 2048
    noverlap = 1728  # 320-sample hop = 20 ms (50 Hz)
    freqs, _, Z = stft(
        nd,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Z).astype(np.float32)
    n_frames = mag.shape[1]
    fps = float(sample_rate) / float(nperseg - noverlap)  # 50 Hz
    frames_per_bin = max(1, int(round(step_s * fps)))  # 25 frames

    # Gaussian semitone chroma filterbank (65–2200 Hz)
    c_mat = np.zeros((12, len(freqs)), dtype=np.float32)
    c_idxs = np.nonzero((freqs >= 65.0) & (freqs <= 2200.0))[0]
    for i in c_idxs:
        midi = 69.0 + 12.0 * math.log2(float(freqs[i]) / 440.0)
        pc_f = midi % 12.0
        for pc in range(12):
            diff = abs(pc_f - pc)
            diff = min(diff, 12.0 - diff)
            w = math.exp(-0.5 * (diff / 0.5) ** 2)
            if w > 1e-3:
                c_mat[pc, i] = w
    col_sum = c_mat.sum(axis=0, keepdims=True)
    col_sum = np.where(col_sum > 1e-6, col_sum, 1.0)
    c_mat /= col_sum

    chroma_all = c_mat @ mag  # (12, n_frames)
    frame_rms = np.sqrt(np.mean(mag * mag, axis=0) + 1e-12)
    c0 = int(0.05 * n_frames)
    c1 = max(c0 + 1, int(0.95 * n_frames))
    peak_rms = float(np.percentile(frame_rms[c0:c1], 98)) if c1 > c0 else float(np.max(frame_rms))
    active_thresh = max(1e-5, peak_rms * (10.0 ** (-35.0 / 20.0)))

    # Circle-of-fifths angles for harmonious hue mapping
    fifths_angles = np.zeros(12, dtype=np.float64)
    for pos, pc in enumerate(_FIFTHS_ORDER):
        fifths_angles[pc] = (2.0 * math.pi * pos) / 12.0
    cos_ang = np.cos(fifths_angles)
    sin_ang = np.sin(fifths_angles)

    n_bins = max(1, (n_frames + frames_per_bin - 1) // frames_per_bin)
    bin_chroma_unit = np.zeros((12, n_bins), dtype=np.float64)
    bin_active = np.zeros(n_bins, dtype=bool)
    bin_fullness = np.zeros(n_bins, dtype=np.float64)
    bin_hue = np.zeros(n_bins, dtype=np.float64)
    bin_notes: list[str] = []

    for bi in range(n_bins):
        f0 = bi * frames_per_bin
        f1 = min(n_frames, f0 + frames_per_bin)
        if f1 <= f0:
            bin_notes.append("")
            continue
        rms_b = float(np.mean(frame_rms[f0:f1]))
        if rms_b <= active_thresh:
            bin_notes.append("")
            continue
        cv = chroma_all[:, f0:f1].mean(axis=1).astype(np.float64)
        c_sum = float(np.sum(cv))
        c_norm = float(np.linalg.norm(cv))
        if c_sum < 1e-8 or c_norm < 1e-8:
            bin_notes.append("")
            continue
        bin_active[bi] = True
        p = cv / c_sum
        bin_chroma_unit[:, bi] = cv / c_norm
        eff_notes = math.exp(float(-np.sum(p * np.log(p + 1e-12))))
        bin_fullness[bi] = float(np.clip((eff_notes - 3.5) / (11.8 - 3.5), 0.0, 1.0))

        # Hue from circle-of-fifths weighted angle
        vx = float(np.dot(p, cos_ang))
        vy = float(np.dot(p, sin_ang))
        bin_hue[bi] = (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0

        # Top 2 or 3 dominant note names
        top_idx = np.argsort(-cv)[:3]
        chosen = [int(top_idx[0]), int(top_idx[1])]
        if cv[top_idx[2]] >= 0.5 * cv[top_idx[0]]:
            chosen.append(int(top_idx[2]))
        bin_notes.append(" · ".join(_PITCH_CLASS_NAMES[pc] for pc in chosen))

    # 1.5s chord-change strength (lag = 3 bins)
    bin_change = np.zeros(n_bins, dtype=np.float64)
    for bi in range(3, n_bins):
        if bin_active[bi] and bin_active[bi - 3]:
            cos_sim = float(np.dot(bin_chroma_unit[:, bi], bin_chroma_unit[:, bi - 3]))
            raw_shift = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
            bin_change[bi] = float(np.clip(raw_shift / 0.45, 0.0, 1.0))

    # Discrete chord-change marker timestamps
    pk_idxs, _ = find_peaks(bin_change, distance=2, height=0.35, prominence=0.12)
    changes_out = [round((int(idx) + 0.5) * step_s, 2) for idx in pk_idxs]

    bins_out: list[dict[str, object]] = []
    for bi in range(n_bins):
        bins_out.append({
            "t": round(bi * step_s, 2),
            "active": 1 if bin_active[bi] else 0,
            "full": round(float(bin_fullness[bi]), 3),
            "chg": round(float(bin_change[bi]), 3),
            "hue": int(round(bin_hue[bi])),
            "notes": bin_notes[bi],
        })

    dur_min = max(0.1, (n / float(sample_rate)) / 60.0)
    act_mask = bin_active
    avg_full = float(np.mean(bin_fullness[act_mask])) if np.any(act_mask) else 0.0
    var_pct = float(100.0 * np.mean(bin_change[act_mask])) if np.any(act_mask) else 0.0

    return {
        "method": CHORD_FLOW_METHOD,
        "step_s": step_s,
        "avg_fullness": round(avg_full, 3),
        "changes_per_min": round(len(changes_out) / dur_min, 1),
        "variety_pct": round(var_pct, 1),
        "bins": bins_out,
        "changes": changes_out,
    }


def ensure_chord_flow(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache 0.5s non-drum chord fullness & change ribbon if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    cf = existing.get("chord_flow")
    if isinstance(cf, dict) and cf.get("method") == CHORD_FLOW_METHOD and isinstance(cf.get("bins"), list):
        return existing

    stems = get_stem_paths(track_id, stems_dir)
    sr = 16000
    nd_names = [s for s in ("bass", "guitar", "piano", "other") if stems[s].exists() and stems[s].stat().st_size > 0]
    if nd_names:
        parts = [_decode_audio_mono(stems[s], sample_rate=sr) for s in nd_names]
        m = min(len(p) for p in parts)
        non_drum_mono = np.zeros(m, dtype=np.float32)
        for p in parts:
            non_drum_mono += p[:m]
    elif (
        stems["instrumental"].exists() and stems["instrumental"].stat().st_size > 0
        and stems["drums"].exists() and stems["drums"].stat().st_size > 0
    ):
        inst_m = _decode_audio_mono(stems["instrumental"], sample_rate=sr)
        drm_m = _decode_audio_mono(stems["drums"], sample_rate=sr)
        m = min(len(inst_m), len(drm_m))
        non_drum_mono = (inst_m[:m] - drm_m[:m]).astype(np.float32)
    else:
        return existing

    chord_flow = _extract_chord_flow(non_drum_mono, sample_rate=sr)
    payload = {**existing, "chord_flow": chord_flow}
    _save_features_payload(payload, track_id, features_dir)
    return payload


def _extract_vocal_contour(
    vocal_pitch: dict,
    duration_s: float,
    vocals_mono: np.ndarray | None = None,
    instrumental_mono: np.ndarray | None = None,
    sample_rate: int = 16000,
    win_s: float = 4.0,
    step_s: float = 1.0,
) -> dict[str, object]:
    """Compute sliding-window Vocal Range, Connected Notes, and Vocal Pitch
    from cached CREPE vocal_pitch, gated by a lyrics-independent foreground
    vocal prominence check (250–3500 Hz SNR + overall level vs backing).
    """
    hop_s = float(vocal_pitch.get("hop_s", 0.025))
    midi_raw = np.array(
        [np.nan if x is None else float(x) for x in (vocal_pitch.get("midi") or [])],
        dtype=np.float64,
    )
    empty: dict[str, object] = {
        "method": VOCAL_CONTOUR_METHOD,
        "win_s": win_s,
        "step_s": step_s,
        "points": [],
    }
    if midi_raw.size < 10 or hop_s <= 0:
        return empty

    # Smooth finite voiced midi strictly inside contiguous voiced runs (5-frame = 125 ms median filter)
    sm = midi_raw.copy()
    fin = np.isfinite(midi_raw)
    n = len(midi_raw)
    i = 0
    while i < n:
        if not fin[i]:
            i += 1
            continue
        j = i
        while j < n and fin[j]:
            j += 1
        if (j - i) >= 3:
            sm[i:j] = median_filter(midi_raw[i:j], size=5, mode="nearest")
        i = j

    # Optional foreground vocal prominence envelopes on a shared 50 Hz (20 ms) grid
    has_audio = (
        vocals_mono is not None
        and instrumental_mono is not None
        and min(len(vocals_mono), len(instrumental_mono)) >= sample_rate
    )
    p_voc_mid: np.ndarray | None = None
    p_inst_mid: np.ndarray | None = None
    voc_rms_50: np.ndarray | None = None
    inst_rms_50: np.ndarray | None = None
    voiced_50: np.ndarray | None = None
    fps_50 = 50.0
    n_50 = 0
    if has_audio:
        assert vocals_mono is not None and instrumental_mono is not None
        na = min(len(vocals_mono), len(instrumental_mono))
        vm_sig = np.asarray(vocals_mono[:na], dtype=np.float32)
        im_sig = np.asarray(instrumental_mono[:na], dtype=np.float32)
        mix_sig = vm_sig + im_sig
        gain = _normalize_active_mix_gain(mix_sig, sr=sample_rate)
        vm_sig = vm_sig * gain
        im_sig = im_sig * gain

        nperseg = 1024
        hop_50 = max(1, int(round(sample_rate / fps_50)))  # 320 samples = 20 ms
        noverlap = nperseg - hop_50  # 704
        freqs, _, Zv = stft(vm_sig, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros", padded=True)
        _, _, Zi = stft(im_sig, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros", padded=True)
        n_50 = min(Zv.shape[1], Zi.shape[1])
        bm = (freqs >= 250.0) & (freqs <= 3500.0)
        p_voc_mid = np.sum(np.abs(Zv[bm, :n_50]) ** 2, axis=0).astype(np.float64)
        p_inst_mid = np.sum(np.abs(Zi[bm, :n_50]) ** 2, axis=0).astype(np.float64)

        def _env50(sig: np.ndarray) -> np.ndarray:
            win = max(1, int(round(0.040 * sample_rate)))  # 40 ms
            hw = win // 2
            cs = np.concatenate([[0.0], np.cumsum(sig.astype(np.float64) ** 2)])
            ctrs = np.arange(n_50, dtype=np.int64) * hop_50
            a = np.clip(ctrs - hw, 0, len(sig))
            b = np.clip(ctrs + hw, 0, len(sig))
            return np.sqrt((cs[b] - cs[a]) / np.maximum(1, b - a) + 1e-12)

        voc_rms_50 = _env50(vm_sig)
        inst_rms_50 = _env50(im_sig)
        t_50 = np.arange(n_50, dtype=np.float64) / fps_50
        t_vp = np.arange(n, dtype=np.float64) * hop_s
        voiced_50 = np.interp(t_50, t_vp, fin.astype(np.float64)) >= 0.5

    dur = float(duration_s) if duration_s and duration_s > 0 else float(n * hop_s)
    half_w = 0.5 * win_s
    step250 = max(1, int(round(0.250 / hop_s)))  # 10 frames @ 40 Hz
    min_voiced_frames = max(12, int(round(0.60 / hop_s)))  # >= 0.6s voiced inside 4s window

    points: list[dict[str, object]] = []
    t = 0.5 * step_s
    while t < dur:
        i0 = max(0, int(round((t - half_w) / hop_s)))
        i1 = min(n, int(round((t + half_w) / hop_s)))
        seg = sm[i0:i1]
        sfin = np.isfinite(seg)
        if int(np.sum(sfin)) >= min_voiced_frames:
            is_bg = False
            snr_db_val: float | None = None
            if has_audio and p_voc_mid is not None and p_inst_mid is not None and voc_rms_50 is not None and inst_rms_50 is not None:
                f0 = max(0, int(round((t - half_w) * fps_50)))
                f1 = min(n_50, int(round((t + half_w) * fps_50)))
                if f1 - f0 >= 10:
                    # Evaluate across the WHOLE 4s window so a brief distorted chop poking out
                    # for 0.5s inside a buried instrumental drop doesn't fake a foreground vocal
                    snr_mid_db = float(10.0 * math.log10((float(np.mean(p_voc_mid[f0:f1])) + 1e-12) / (float(np.mean(p_inst_mid[f0:f1])) + 1e-12)))
                    v_rms = float(np.sqrt(np.mean(voc_rms_50[f0:f1] ** 2) + 1e-12))
                    i_rms = float(np.sqrt(np.mean(inst_rms_50[f0:f1] ** 2) + 1e-12))
                    tot_diff_db = float(20.0 * math.log10((v_rms + 1e-6) / (i_rms + 1e-6)))
                    voc_abs_db = float(20.0 * math.log10(v_rms / 0.1 + 1e-6))
                    snr_db_val = round(snr_mid_db, 1)
                    if not (snr_mid_db >= -3.5 and tot_diff_db >= -16.0 and voc_abs_db >= -28.0):
                        is_bg = True

            if is_bg:
                points.append({
                    "t": round(t, 2),
                    "v": 0,
                    "bg": 1,
                    "snr_db": snr_db_val,
                    "range": None,
                    "range_st": None,
                    "smooth": None,
                    "smooth_pct": None,
                    "pitch": None,
                    "note": None,
                    "midi": None,
                })
                t += step_s
                continue

            vals = seg[sfin]
            range_st = float(np.percentile(vals, 90) - np.percentile(vals, 10))
            range_score = float(np.clip((range_st - 2.0) / (11.0 - 2.0), 0.0, 1.0))

            if len(seg) > step250:
                valid_pairs = sfin[:-step250] & sfin[step250:]
                d250 = np.abs(seg[step250:][valid_pairs] - seg[:-step250][valid_pairs])
                if d250.size >= 3:
                    smooth_frac = float(np.mean((d250 >= 0.3) & (d250 <= 2.5)))
                    smooth_score = float(np.clip((smooth_frac - 0.15) / (0.75 - 0.15), 0.0, 1.0))
                else:
                    smooth_frac = float("nan")
                    smooth_score = float("nan")
            else:
                smooth_frac = float("nan")
                smooth_score = float("nan")

            med_midi = float(np.median(vals))
            # Widened visual ruler E3 (52) -> B4 (71) so lower/male & bright voices don't clip flat
            pitch_score = float(np.clip((med_midi - 52.0) / (71.0 - 52.0), 0.0, 1.0))

            points.append({
                "t": round(t, 2),
                "v": 1,
                "bg": 0,
                "snr_db": snr_db_val,
                "range": round(range_score, 3),
                "range_st": round(range_st, 1),
                "smooth": round(smooth_score, 3) if math.isfinite(smooth_score) else None,
                "smooth_pct": int(round(100.0 * smooth_frac)) if math.isfinite(smooth_frac) else None,
                "pitch": round(pitch_score, 3),
                "note": _midi_to_note_name(med_midi),
                "midi": round(med_midi, 1),
            })
        else:
            points.append({
                "t": round(t, 2),
                "v": 0,
                "bg": 0,
                "snr_db": None,
                "range": None,
                "range_st": None,
                "smooth": None,
                "smooth_pct": None,
                "pitch": None,
                "note": None,
                "midi": None,
            })
        t += step_s

    return {
        "method": VOCAL_CONTOUR_METHOD,
        "win_s": win_s,
        "step_s": step_s,
        "points": points,
    }


def ensure_vocal_contour(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> dict | None:
    """Compute and cache vocal contour curves (Vocal Range, Connected Notes, Pitch) if missing."""
    existing = load_track_features(track_id, features_dir)
    if not existing:
        return None
    vc = existing.get("vocal_contour")
    if isinstance(vc, dict) and vc.get("method") == VOCAL_CONTOUR_METHOD and isinstance(vc.get("points"), list):
        return existing
    vp = existing.get("vocal_pitch")
    if not isinstance(vp, dict):
        return existing

    vocals_mono: np.ndarray | None = None
    instrumental_mono: np.ndarray | None = None
    stems = get_stem_paths(track_id, stems_dir)
    sr = 16000
    if (
        stems["vocals"].exists() and stems["vocals"].stat().st_size > 0
        and stems["instrumental"].exists() and stems["instrumental"].stat().st_size > 0
    ):
        vocals_mono = _decode_audio_mono(stems["vocals"], sample_rate=sr)
        instrumental_mono = _decode_audio_mono(stems["instrumental"], sample_rate=sr)

    dur_s = float(existing.get("duration_s") or 0.0)
    vocal_contour = _extract_vocal_contour(
        vp,
        duration_s=dur_s,
        vocals_mono=vocals_mono,
        instrumental_mono=instrumental_mono,
        sample_rate=sr,
    )
    payload = {**existing, "vocal_contour": vocal_contour}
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
    return {stem: track_dir / f"{stem}.opus" for stem in ALL_STEM_SOURCES}


def get_available_stems(track_id: str, stems_dir: Path = DEFAULT_STEMS_DIR) -> list[str]:
    """Return ordered list of stem names whose audio files exist on disk for track_id."""
    stems = get_stem_paths(track_id, stems_dir)
    return [stem for stem in ALL_STEM_SOURCES if stems[stem].exists() and stems[stem].stat().st_size > 0]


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


def has_full_stems(
    track_id: str,
    stems_dir: Path = DEFAULT_STEMS_DIR,
    features_dir: Path = DEFAULT_FEATURES_DIR,
) -> bool:
    """Return True only when all 6 htdemucs_6s stems + instrumental + loudness curves + vocal pitch exist."""
    stems = get_stem_paths(track_id, stems_dir)
    feat = get_features_path(track_id, features_dir)
    if not feat.exists():
        return False
    for stem in ALL_STEM_SOURCES:
        if not (stems[stem].exists() and stems[stem].stat().st_size > 0):
            return False
    try:
        data = json.loads(feat.read_text(encoding="utf-8"))
        loudness = data.get("loudness") if isinstance(data.get("loudness"), dict) else {}
        return bool(data.get("vocal_pitch")) and all(
            isinstance(loudness.get(stem), list) and len(loudness[stem]) > 0
            for stem in ALL_STEM_SOURCES
        )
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

    report("Scoring per-beat felt clarity...")
    inst_path = get_stem_paths(track_id)["instrumental"]
    if inst_path.exists() and inst_path.stat().st_size > 0:
        felt_audio = _decode_audio_stereo(inst_path, sample_rate=16000)
        beats["felt_strength"] = _extract_felt_beat_strength(felt_audio, beats["beat_times"], sample_rate=16000)
        beats["felt_source"] = "instrumental"
    else:
        beats["felt_strength"] = _extract_felt_beat_strength(mix_stereo, beats["beat_times"], sample_rate=BEAT_THIS_SR)
        beats["felt_source"] = "mix"
    beats["felt_method"] = "hpss_kick_snap_v1"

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
    model_name: str = DEMUCS_MODEL_NAME,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Separate 6 stems with htdemucs_6s (+ instrumental mix) and extract loudness + neural vocal pitch."""
    import torch
    from demucs.apply import apply_model

    def report(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    report("Decoding audio...")
    mix_stereo = _decode_audio_stereo(audio_path, sample_rate=DEMUCS_SR)
    duration_s = round(mix_stereo.shape[1] / DEMUCS_SR, 3)

    report(f"Loading {model_name} model...")
    model = _get_demucs_model(model_name)
    source_names = list(model.sources)
    vocals_idx = source_names.index("vocals")

    report(f"Separating {len(source_names)} stems with {model_name}...")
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

    stem_arrays: dict[str, np.ndarray] = {
        name: sources[idx].cpu().numpy()
        for idx, name in enumerate(source_names)
    }
    vocals_stereo = stem_arrays["vocals"]
    instrumental_stereo = (sources.sum(dim=0) - sources[vocals_idx]).cpu().numpy()
    stem_arrays["instrumental"] = instrumental_stereo

    report("Saving isolated audio stems...")
    stem_paths = get_stem_paths(track_id, stems_dir)
    saved_stems: list[str] = []
    for stem_name in ALL_STEM_SOURCES:
        if stem_name in stem_arrays:
            _encode_stereo_opus(stem_arrays[stem_name], stem_paths[stem_name], sample_rate=DEMUCS_SR)
            saved_stems.append(stem_name)

    report("Computing stem loudness envelopes...")
    loudness: dict[str, list[float]] = {
        "full": _compute_loudness_curve(mix_stereo, LOUDNESS_BINS),
    }
    for stem_name in saved_stems:
        loudness[stem_name] = _compute_loudness_curve(stem_arrays[stem_name], LOUDNESS_BINS)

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
    report("Scoring per-beat felt clarity...")
    beats = {
        **beats,
        "felt_method": "hpss_kick_snap_v1",
        "felt_source": "instrumental",
        "felt_strength": _extract_felt_beat_strength(
            instrumental_stereo,
            beats.get("beat_times") or [],
            sample_rate=DEMUCS_SR,
        ),
    }

    payload = {
        "version": 2,
        "track_id": track_id,
        "duration_s": duration_s,
        "separator": model_name,
        "stems": saved_stems,
        "loudness_bins": LOUDNESS_BINS,
        "loudness": loudness,
        "vocal_pitch": vocal_pitch,
        "vocal_energy": vocal_energy,
        "instrumental_pitch": instrumental_pitch,
        "beats": beats,
    }

    report("Predicting Alt-Tab moments...")
    g = math.gcd(22050, DEMUCS_SR)
    mix_22k = resample_poly(np.mean(mix_stereo, axis=0), 22050 // g, DEMUCS_SR // g).astype(np.float32, copy=False)
    voc_22k = resample_poly(np.mean(vocals_stereo, axis=0), 22050 // g, DEMUCS_SR // g).astype(np.float32, copy=False)
    inst_22k = resample_poly(np.mean(instrumental_stereo, axis=0), 22050 // g, DEMUCS_SR // g).astype(np.float32, copy=False)
    payload["alt_tab"] = _extract_alt_tab_predictions(mix_22k, voc_22k, inst_22k, payload, sample_rate=22050)

    if "drums" in stem_arrays:
        report("Computing 6 core section metrics...")
        drums_22k = resample_poly(np.mean(stem_arrays["drums"], axis=0), 22050 // g, DEMUCS_SR // g).astype(
            np.float32, copy=False
        )
        non_drum_stereo = np.zeros_like(vocals_stereo)
        for sname in ("vocals", "bass", "guitar", "piano", "other"):
            if sname in stem_arrays:
                non_drum_stereo = non_drum_stereo + stem_arrays[sname]
        non_drums_22k = resample_poly(np.mean(non_drum_stereo, axis=0), 22050 // g, DEMUCS_SR // g).astype(
            np.float32, copy=False
        )
        section_metrics, upgraded_felt = _extract_section_metrics(
            drums_mono=drums_22k,
            vocals_mono=voc_22k,
            non_drums_mono=non_drums_22k,
            features=payload,
            sample_rate=22050,
        )
        payload["section_metrics"] = section_metrics
        if upgraded_felt is not None and len(upgraded_felt) == len(beats.get("beat_times") or []):
            payload["beats"] = {
                **beats,
                "felt_method": FELT_BEATS_DRUM_METHOD,
                "felt_source": "drums",
                "felt_strength": upgraded_felt,
            }

    _save_features_payload(payload, track_id, features_dir)

    report("Done")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="extract-stems",
        description="Separate 6 stems (htdemucs_6s) and extract neural vocal pitch (torchcrepe).",
    )
    parser.add_argument("track_ids", nargs="*", help="Track ID(s) or substring(s) of track name to process.")
    parser.add_argument("--all", action="store_true", help="Process all downloaded tracks in manifest.csv.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Upgrade already-extracted tracks (missing any of the 6 htdemucs_6s stems) to full 6 stems.",
    )
    parser.add_argument("--force", action="store_true", help="Re-extract even if all 6 stems already exist.")
    parser.add_argument("--model", default=DEMUCS_MODEL_NAME, help=f"Demucs model name (default: {DEMUCS_MODEL_NAME}).")
    parser.add_argument("--crepe-model", default="tiny", choices=("tiny", "full"), help="torchcrepe model size.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--stems-dir", type=Path, default=DEFAULT_STEMS_DIR)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    args = parser.parse_args(argv)

    if not args.all and not args.backfill and not args.track_ids:
        parser.error("Provide one or more track IDs/name queries, --backfill, or --all.")

    df = pd.read_csv(args.manifest, dtype=str, keep_default_na=False) if args.manifest.exists() else pd.DataFrame()
    manifest_map: dict[str, tuple[str, Path]] = {}
    for _, row in df.iterrows():
        sid = row.get("spotify_id", "").strip()
        if not sid:
            continue
        ap_raw = row.get("audio_path", "").strip()
        ap = Path(ap_raw) if ap_raw else args.audio_dir / f"{sid}.opus"
        if not ap.is_file():
            ap = args.audio_dir / f"{sid}.opus"
        if ap.is_file():
            label = f"{row.get('artist_names', '').strip()} - {row.get('track_name', '').strip()}"
            manifest_map[sid] = (label, ap)

    targets: list[tuple[str, str, Path]] = []

    if args.all:
        for sid, (label, ap) in manifest_map.items():
            targets.append((sid, label, ap))
    elif args.backfill:
        if args.stems_dir.exists():
            for track_dir in sorted(args.stems_dir.iterdir()):
                if not track_dir.is_dir():
                    continue
                sid = track_dir.name
                if not args.force and has_full_stems(sid, args.stems_dir, args.features_dir):
                    continue
                if sid in manifest_map:
                    label, ap = manifest_map[sid]
                    targets.append((sid, label, ap))
                else:
                    cand = args.audio_dir / f"{sid}.opus"
                    if cand.exists():
                        targets.append((sid, sid, cand))
                    else:
                        print(f"[skip] Audio not found for existing stem dir: {sid}")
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

    # Deduplicate preserving order
    seen: set[str] = set()
    unique_targets = []
    for item in targets:
        if item[0] not in seen:
            seen.add(item[0])
            unique_targets.append(item)

    if not unique_targets:
        print("All targeted tracks already have full 6-stem extractions.")
        return

    total = len(unique_targets)
    for idx, (sid, label, ap) in enumerate(unique_targets, start=1):
        if not args.force and has_full_stems(sid, args.stems_dir, args.features_dir):
            print(f"[{idx}/{total}][cached] {label} ({sid})")
            continue
        print(f"[{idx}/{total}][extract] {label} ({sid})...")
        separate_and_analyze_track(
            audio_path=ap,
            track_id=sid,
            stems_dir=args.stems_dir,
            features_dir=args.features_dir,
            crepe_model=args.crepe_model,
            model_name=args.model,
            progress_cb=lambda m: print(f"  -> {m}"),
        )
        print(f"[{idx}/{total}][done] {label} ({sid})")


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
        ap_raw = row.get("audio_path", "").strip()
        ap = Path(ap_raw) if ap_raw else args.audio_dir / f"{sid}.opus"
        if not ap.is_file():
            ap = args.audio_dir / f"{sid}.opus"
        if ap.is_file():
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
