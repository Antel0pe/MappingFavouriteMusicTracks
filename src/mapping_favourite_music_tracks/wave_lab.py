"""Section-level vocal waveform & spectral manipulation engine ("Wave Lab").

Provides fast, pure-NumPy/SciPy inspection and modification of isolated vocal
sections across the three fundamental dimensions of raw audio:
  1. Amplitude  — global vocal gain, upward compression, and time-varying loudness curve
  2. Frequency  — formant-preserving time-varying pitch shift (phase vocoder + cepstral/liftered envelope)
  3. Timbre     — vowel/formant openness shift, belt/effort harmonic saturation + presence,
                  dynamic consonant de-essing/crisping (4.2-10 kHz), and high-air shelf (>6.5 kHz)
"""

from __future__ import annotations

import io
import subprocess
import wave
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

LAB_SR = 44100
DEFAULT_NUM_POINTS = 12
DISPLAY_BINS = 220

# Small LRU cache of decoded stereo section clips: (vocals_path, inst_path, mtime_v, mtime_i, start_ms, end_ms)
_SECTION_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MAX_CACHE_ITEMS = 12


def decode_section_stereo(audio_path: Path, start_s: float, end_s: float, sample_rate: int = LAB_SR) -> np.ndarray:
    """Decode [start_s, end_s] of an audio file via ffmpeg into float32 stereo (2, N)."""
    dur = max(0.1, float(end_s) - float(start_s))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(start_s)):.4f}",
        "-t",
        f"{dur:.4f}",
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
        n_fallback = max(1, int(round(dur * sample_rate)))
        return np.zeros((2, n_fallback), dtype=np.float32)
    return data.reshape(-1, 2).T.copy()


def get_cached_section_stems(
    vocals_path: Path,
    instrumental_path: Path,
    start_s: float,
    end_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return length-matched (vocals_stereo, instrumental_stereo) for [start_s, end_s]."""
    s_ms = int(round(max(0.0, float(start_s)) * 1000))
    e_ms = int(round(max(float(start_s) + 0.15, float(end_s)) * 1000))
    key = (
        str(vocals_path.resolve()),
        str(instrumental_path.resolve()),
        vocals_path.stat().st_mtime_ns,
        instrumental_path.stat().st_mtime_ns,
        s_ms,
        e_ms,
    )
    cached = _SECTION_CACHE.get(key)
    if cached is not None:
        _SECTION_CACHE.move_to_end(key)
        return cached

    v = decode_section_stereo(vocals_path, s_ms / 1000.0, e_ms / 1000.0, LAB_SR)
    inst = decode_section_stereo(instrumental_path, s_ms / 1000.0, e_ms / 1000.0, LAB_SR)
    n = min(v.shape[1], inst.shape[1])
    v = v[:, :n]
    inst = inst[:, :n]

    _SECTION_CACHE[key] = (v, inst)
    while len(_SECTION_CACHE) > _MAX_CACHE_ITEMS:
        _SECTION_CACHE.popitem(last=False)
    return v, inst


def inspect_section(
    vocals_path: Path,
    instrumental_path: Path,
    start_s: float,
    end_s: float,
    features: dict | None = None,
    num_points: int = DEFAULT_NUM_POINTS,
) -> dict[str, object]:
    """Compute visual waveforms, baseline loudness & pitch curves, and anchor points for Wave Lab UI."""
    vocals, inst = get_cached_section_stems(vocals_path, instrumental_path, start_s, end_s)
    n_samples = vocals.shape[1]
    dur_s = n_samples / LAB_SR
    v_mono = 0.5 * (vocals[0] + vocals[1])
    i_mono = 0.5 * (inst[0] + inst[1])

    # 1. High-resolution display bins (waveform peaks + loudness dB)
    n_bins = min(DISPLAY_BINS, max(24, int(dur_s * 30)))
    edges = np.linspace(0, n_samples, n_bins + 1, dtype=int)
    v_peaks = np.zeros(n_bins, dtype=np.float32)
    i_peaks = np.zeros(n_bins, dtype=np.float32)
    v_rms = np.zeros(n_bins, dtype=np.float32)

    for b in range(n_bins):
        s0, s1 = int(edges[b]), int(edges[b + 1])
        if s1 > s0:
            seg_v = v_mono[s0:s1]
            seg_i = i_mono[s0:s1]
            v_peaks[b] = float(np.max(np.abs(seg_v)))
            i_peaks[b] = float(np.max(np.abs(seg_i)))
            v_rms[b] = float(np.sqrt(np.mean(seg_v * seg_v) + 1e-10))

    max_vp = max(float(np.max(v_peaks)), 1e-4)
    max_ip = max(float(np.max(i_peaks)), 1e-4)
    v_peaks_norm = [round(float(x / max_vp), 4) for x in v_peaks]
    i_peaks_norm = [round(float(x / max_ip), 4) for x in i_peaks]

    # Smooth RMS in dB relative to section median active vocal level
    active_rms = v_rms[v_rms > np.percentile(v_rms, 25)]
    ref_rms = float(np.median(active_rms)) if active_rms.size else float(np.mean(v_rms) + 1e-6)
    ref_rms = max(ref_rms, 1e-5)
    v_db = 20.0 * np.log10(np.maximum(v_rms, 1e-6) / ref_rms)
    v_db_smooth = uniform_filter1d(np.clip(v_db, -24.0, 14.0), size=3)

    # 2. Anchor points for draggable loudness curve (baseline dB at each point + editable delta=0)
    num_points = max(4, min(24, int(num_points)))
    anchor_norm_x = np.linspace(0.0, 1.0, num_points)
    bin_x = np.linspace(0.0, 1.0, n_bins)
    anchor_base_db = np.interp(anchor_norm_x, bin_x, v_db_smooth)

    # 3. Extract baseline vocal pitch contour over [start_s, end_s] from features.json (or FFT fallback)
    pitch_midi_bins: list[float | None] = [None] * n_bins
    voiced_vals: list[float] = []

    vp = (features or {}).get("vocal_pitch") if isinstance(features, dict) else None
    if isinstance(vp, dict) and isinstance(vp.get("midi"), list):
        hop_s = float(vp.get("hop_s") or 0.025)
        midi_arr = vp["midi"]
        bin_times = start_s + (np.arange(n_bins) + 0.5) * (dur_s / n_bins)
        for b, t_abs in enumerate(bin_times):
            idx = int(round(t_abs / hop_s))
            if 0 <= idx < len(midi_arr) and midi_arr[idx] is not None:
                val = float(midi_arr[idx])
                pitch_midi_bins[b] = round(val, 2)
                voiced_vals.append(val)

    if not voiced_vals:
        # Lightweight autocorrelation/harmonic fallback if pitch wasn't in features
        pitch_midi_bins, voiced_vals = _estimate_pitch_fallback(v_mono, LAB_SR, n_bins)

    median_midi = float(np.median(voiced_vals)) if voiced_vals else 60.0
    midi_min = float(min(voiced_vals)) - 6.0 if voiced_vals else 48.0
    midi_max = float(max(voiced_vals)) + 6.0 if voiced_vals else 72.0
    if midi_max - midi_min < 14.0:
        center = 0.5 * (midi_min + midi_max)
        midi_min, midi_max = center - 7.0, center + 7.0

    # Interpolate a continuous baseline pitch line across anchor points so the user sees the phrase shape
    valid_idx = [i for i, m in enumerate(pitch_midi_bins) if m is not None]
    if len(valid_idx) >= 2:
        vx = np.array([bin_x[i] for i in valid_idx])
        vy = np.array([float(pitch_midi_bins[i]) for i in valid_idx])
        vy_smooth = uniform_filter1d(vy, size=min(5, len(vy)))
        anchor_base_midi = np.interp(anchor_norm_x, vx, vy_smooth)
    else:
        anchor_base_midi = np.full(num_points, median_midi)

    # 4. Quick spectral timbre breakdown of the isolated vocal section
    win = np.hanning(len(v_mono))
    spec = np.abs(np.fft.rfft(v_mono * win)) ** 2
    freqs = np.fft.rfftfreq(len(v_mono), 1.0 / LAB_SR)
    tot = float(np.sum(spec)) + 1e-12
    timbre_profile = {
        "warmth_pct": round(100.0 * float(np.sum(spec[(freqs >= 80) & (freqs < 450)])) / tot, 1),
        "body_pct": round(100.0 * float(np.sum(spec[(freqs >= 450) & (freqs < 1600)])) / tot, 1),
        "belt_presence_pct": round(100.0 * float(np.sum(spec[(freqs >= 1600) & (freqs < 4200)])) / tot, 1),
        "consonants_pct": round(100.0 * float(np.sum(spec[(freqs >= 4200) & (freqs < 10000)])) / tot, 1),
        "air_pct": round(100.0 * float(np.sum(spec[freqs >= 10000])) / tot, 1),
    }

    return {
        "start_s": round(float(start_s), 3),
        "end_s": round(float(start_s + dur_s), 3),
        "duration_s": round(float(dur_s), 3),
        "sample_rate": LAB_SR,
        "num_points": num_points,
        "vocal_peaks": v_peaks_norm,
        "instrumental_peaks": i_peaks_norm,
        "loudness_db": [round(float(x), 2) for x in v_db_smooth],
        "pitch_midi": pitch_midi_bins,
        "midi_min": round(midi_min, 1),
        "midi_max": round(midi_max, 1),
        "median_midi": round(median_midi, 2),
        "anchors": {
            "norm_x": [round(float(x), 4) for x in anchor_norm_x],
            "base_db": [round(float(x), 2) for x in anchor_base_db],
            "base_midi": [round(float(x), 2) for x in anchor_base_midi],
        },
        "timbre_profile": timbre_profile,
    }


def _estimate_pitch_fallback(mono: np.ndarray, sr: int, n_bins: int) -> tuple[list[float | None], list[float]]:
    """Simple harmonic-product fallback pitch estimator when torchcrepe features aren't loaded."""
    edges = np.linspace(0, len(mono), n_bins + 1, dtype=int)
    out: list[float | None] = [None] * n_bins
    voiced: list[float] = []
    win_len = 2048
    hann = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, 1.0 / sr)
    valid = (freqs >= 90.0) & (freqs <= 850.0)
    rms_thresh = max(1e-4, float(np.sqrt(np.mean(mono * mono))) * 0.28)

    for b in range(n_bins):
        center = (int(edges[b]) + int(edges[b + 1])) // 2
        s0 = max(0, min(len(mono) - win_len, center - win_len // 2))
        if s0 + win_len > len(mono):
            continue
        seg = mono[s0 : s0 + win_len]
        if float(np.sqrt(np.mean(seg * seg))) < rms_thresh:
            continue
        mag = np.abs(np.fft.rfft(seg * hann))
        if not np.any(valid):
            continue
        sub = mag.copy()
        sub[~valid] = 0.0
        idx = int(np.argmax(sub))
        hz = float(freqs[idx])
        if hz >= 90.0:
            midi = 69.0 + 12.0 * float(np.log2(hz / 440.0))
            out[b] = round(midi, 2)
            voiced.append(midi)
    return out, voiced


def _interp_smooth_curve(deltas: list[float], n_target: int) -> np.ndarray:
    """Smoothly interpolate user anchor point deltas across n_target samples/frames using PCHIP."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0 or np.all(np.abs(arr) < 1e-6):
        return np.zeros(n_target, dtype=np.float64)
    if arr.size == 1:
        return np.full(n_target, float(arr[0]), dtype=np.float64)
    x_pts = np.linspace(0.0, 1.0, arr.size)
    x_out = np.linspace(0.0, 1.0, n_target)
    pchip = PchipInterpolator(x_pts, arr)
    return pchip(x_out)


def _phase_vocoder_pitch_formant(
    stereo: np.ndarray,
    pitch_shift_st_per_sample: np.ndarray,
    formant_shift_st: float,
    sr: int = LAB_SR,
) -> np.ndarray:
    """Time-varying pitch shift + independent formant (vowel) shift via STFT phase vocoder + spectral envelope."""
    n_samples = stereo.shape[1]
    n_fft = 2048
    hop = 512

    # Compute STFT for both stereo channels at once: Zxx has shape (2, n_bins, n_frames)
    _, t_frames, Zxx = stft(
        stereo,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
        axis=-1,
    )
    n_bins = Zxx.shape[1]
    n_frames = Zxx.shape[2]

    # Sample pitch shift (semitones) at each STFT frame
    frame_sample_idx = np.clip((t_frames * sr).astype(int), 0, n_samples - 1)
    pitch_st_frames = pitch_shift_st_per_sample[frame_sample_idx]
    pitch_ratios = 2.0 ** (pitch_st_frames / 12.0)  # (n_frames,)
    formant_ratio = float(2.0 ** (formant_shift_st / 12.0))

    mag = np.abs(Zxx)  # (2, n_bins, n_frames)
    phase = np.angle(Zxx)

    # Separate smooth formant spectral envelope from fine harmonic peaks along frequency axis
    # ~36 bins @ 21.5 Hz/bin ≈ 775 Hz smoothing window captures vocal tract resonances cleanly
    log_mag = np.log(mag + 1e-7)
    env_log = uniform_filter1d(log_mag, size=36, axis=1, mode="nearest")
    fine_log = log_mag - env_log  # harmonic comb structure

    # Instantaneous frequency estimation via frame-to-frame phase advance
    omega_bins = 2.0 * np.pi * hop * np.arange(n_bins, dtype=np.float64) / n_fft  # (n_bins,)
    dphi = np.zeros_like(phase, dtype=np.float64)
    dphi[:, :, 1:] = phase[:, :, 1:] - phase[:, :, :-1] - omega_bins[None, :, None]
    # Wrap phase deviation to [-pi, pi]
    dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
    true_phase_adv = omega_bins[None, :, None] + dphi  # rad per hop at each bin

    bins = np.arange(n_bins, dtype=np.float64)
    new_mag = np.zeros_like(mag, dtype=np.float64)
    new_phase_adv = np.zeros_like(true_phase_adv, dtype=np.float64)

    # Warp formant envelope along frequency axis by 1 / formant_ratio
    if abs(formant_shift_st) > 1e-4:
        src_bins_f = bins / formant_ratio
        valid_f = (src_bins_f >= 0.0) & (src_bins_f <= n_bins - 1.001)
        idx_f0 = np.clip(np.floor(src_bins_f).astype(int), 0, n_bins - 2)
        frac_f = (src_bins_f - idx_f0)[None, :, None]
        warped_env_log = (1.0 - frac_f) * env_log[:, idx_f0, :] + frac_f * env_log[:, idx_f0 + 1, :]
        warped_env_log[:, ~valid_f, :] = -16.0
    else:
        warped_env_log = env_log

    # Warp fine harmonic structure and instantaneous frequencies per frame by 1 / pitch_ratios[t]
    # Vectorized over all channels, bins, and frames!
    src_bins_p = bins[:, None] / pitch_ratios[None, :]  # (n_bins, n_frames)
    valid_p = (src_bins_p >= 0.0) & (src_bins_p <= n_bins - 1.001)
    idx_p0 = np.clip(np.floor(src_bins_p).astype(int), 0, n_bins - 2)
    frac_p = src_bins_p - idx_p0  # (n_bins, n_frames)
    frame_grid = np.arange(n_frames)[None, :]  # (1, n_frames)

    for ch in range(2):
        f0 = fine_log[ch, idx_p0, frame_grid]
        f1 = fine_log[ch, idx_p0 + 1, frame_grid]
        warped_fine = (1.0 - frac_p) * f0 + frac_p * f1
        warped_fine[~valid_p] = -16.0
        new_mag[ch] = np.exp(warped_env_log[ch] + warped_fine)
        new_mag[ch, ~valid_p] = 0.0

        # Nearest-bin instantaneous frequency scaled by pitch ratio preserves vertical phase coherence
        idx_p_near = np.clip(np.round(src_bins_p).astype(int), 0, n_bins - 1)
        new_phase_adv[ch] = true_phase_adv[ch, idx_p_near, frame_grid] * pitch_ratios[None, :]

    # Accumulate phase horizontally across frames
    synth_phase = np.zeros_like(new_phase_adv)
    synth_phase[:, :, 0] = phase[:, :, 0]
    synth_phase[:, :, 1:] = phase[:, :, 0:1] + np.cumsum(new_phase_adv[:, :, 1:], axis=2)

    Z_out = new_mag * np.exp(1j * synth_phase)
    _, y_out = istft(
        Z_out,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        input_onesided=True,
        boundary=True,
        time_axis=-1,
        freq_axis=-2,
    )
    if y_out.shape[1] >= n_samples:
        return y_out[:, :n_samples].astype(np.float32)
    pad = np.zeros((2, n_samples - y_out.shape[1]), dtype=np.float32)
    return np.concatenate([y_out.astype(np.float32), pad], axis=1)


def _apply_timbre_sculpting(
    vocals: np.ndarray,
    effort: float,
    consonants: float,
    air: float,
    compression: float,
    sr: int = LAB_SR,
) -> np.ndarray:
    """Apply musical vocal timbre & effort transformations on stereo float32 vocals (2, N).

    Parameters are normalized in [-1.0, +1.0] (compression in [0.0, 1.0]).
    """
    y = vocals.astype(np.float64, copy=True)

    # 1. Upward compression / vocal closeness (brings up quieter syllables without crushing peaks)
    comp_amt = float(np.clip(compression, 0.0, 1.0))
    if effort > 0.0:
        comp_amt = min(1.0, comp_amt + 0.35 * effort)
    if comp_amt > 1e-3:
        mono_sq = 0.5 * (y[0] * y[0] + y[1] * y[1])
        # ~35 ms smooth envelope
        env = np.sqrt(uniform_filter1d(mono_sq, size=int(0.035 * sr)) + 1e-10)
        peak_ref = float(np.percentile(env, 92)) + 1e-6
        norm_env = np.clip(env / peak_ref, 1e-3, 2.0)
        # Gate so dead silence / background bleed (< -38 dB) isn't pulled up
        gate = np.clip((20.0 * np.log10(norm_env + 1e-6) + 38.0) / 12.0, 0.0, 1.0)
        # Upward lift curve
        target_gain = (norm_env ** (-0.42 * comp_amt))
        target_gain = np.clip(target_gain, 0.85, 1.0 + 1.45 * comp_amt)
        gain_curve = 1.0 + gate * (target_gain - 1.0)
        y *= gain_curve[None, :]

    # 2. Effort / Belt Grit (-1..+1): harmonic saturation on 350-3600 Hz core + 1.7-4.0 kHz belt presence
    if abs(effort) > 1e-3:
        sos_belt = butter(2, [1650.0, 4100.0], btype="bandpass", fs=sr, output="sos")
        belt_band = sosfiltfilt(sos_belt, y, axis=1)
        if effort > 0:
            # Harmonic saturation on vocal chest/mid core (400 - 3400 Hz) adds real upper-harmonic bite
            sos_core = butter(2, [400.0, 3400.0], btype="bandpass", fs=sr, output="sos")
            core = sosfiltfilt(sos_core, y, axis=1)
            rms_core = float(np.sqrt(np.mean(core * core)) + 1e-5)
            drive = 1.0 + 3.2 * effort
            # Slight asymmetry generates both 2nd (warm chest) and 3rd (belt edge) harmonics
            driven = np.tanh(drive * (core / (2.2 * rms_core)) + 0.14 * effort) - np.tanh(0.14 * effort)
            sat_layer = driven * (2.2 * rms_core) / drive - core
            # Presence lift (+0 to +6.5 dB on belt band) + harmonic exciter
            pres_gain = (10.0 ** ((6.5 * effort) / 20.0)) - 1.0
            y = y + pres_gain * belt_band + (0.65 * effort) * sat_layer
        else:
            # Soften belt / chest bite
            cut_gain = (10.0 ** ((6.0 * effort) / 20.0)) - 1.0  # negative
            y = y + cut_gain * belt_band

    # 3. Consonants / Sibilance (-1 = dynamic de-esser on s/t/k; +1 = crisp diction boost in 4.2-10 kHz)
    if abs(consonants) > 1e-3:
        sos_sib = butter(2, [4200.0, 10200.0], btype="bandpass", fs=sr, output="sos")
        sib_band = sosfiltfilt(sos_sib, y, axis=1)
        if consonants < 0:
            amt = abs(consonants)
            # Detect sibilant bursts: fast 8ms envelope of 4.2-10k vs vowel body
            sib_env = np.sqrt(uniform_filter1d(0.5 * (sib_band[0] ** 2 + sib_band[1] ** 2), size=int(0.008 * sr)) + 1e-12)
            tot_env = np.sqrt(uniform_filter1d(0.5 * (y[0] ** 2 + y[1] ** 2), size=int(0.015 * sr)) + 1e-12)
            sib_ratio = sib_env / (tot_env + 1e-5)
            # Smooth ducking mask (0 = untouched vowel, up to 0.88 = strong s/t/k attenuation)
            duck = np.clip((sib_ratio - 0.22) * 2.2, 0.0, 1.0) * (0.88 * amt)
            # Also apply gentle baseline trim so harsh hi-mid consonants soften reliably
            base_trim = 0.35 * amt
            atten = np.clip(base_trim + (1.0 - base_trim) * duck, 0.0, 0.90)
            y = y - sib_band * atten[None, :]
        else:
            boost = (10.0 ** ((7.0 * consonants) / 20.0)) - 1.0
            y = y + boost * sib_band

    # 4. Breath / Air (> 6.2 kHz high band)
    if abs(air) > 1e-3:
        sos_air = butter(2, 6200.0, btype="highpass", fs=sr, output="sos")
        air_band = sosfiltfilt(sos_air, y, axis=1)
        air_db = 8.0 * air if air > 0 else 10.0 * air
        air_gain = (10.0 ** (air_db / 20.0)) - 1.0
        y = y + air_gain * air_band

    return y.astype(np.float32)


def render_section_wav(
    vocals_path: Path,
    instrumental_path: Path,
    start_s: float,
    end_s: float,
    params: dict[str, object],
) -> bytes:
    """Render edited section audio into 16-bit stereo WAV bytes for instant browser playback."""
    vocals_orig, inst_orig = get_cached_section_stems(vocals_path, instrumental_path, start_s, end_s)
    n_samples = vocals_orig.shape[1]

    mode = str(params.get("listen_mode") or "mix")  # "mix" | "vocals" | "orig_mix" | "orig_vocals"
    inst_gain_db = float(np.clip(float(params.get("inst_gain_db", 0.0)), -36.0, 12.0))
    inst_gain = 0.0 if inst_gain_db <= -35.5 else float(10.0 ** (inst_gain_db / 20.0))

    if mode == "orig_vocals":
        return _encode_wav_bytes(vocals_orig, LAB_SR)
    if mode == "orig_mix":
        return _encode_wav_bytes(_soft_limit(vocals_orig + inst_gain * inst_orig), LAB_SR)

    # Parse Fundamental 1: Amplitude
    vocal_gain_db = float(np.clip(float(params.get("vocal_gain_db", 0.0)), -18.0, 15.0))
    compression = float(np.clip(float(params.get("compression", 0.0)), 0.0, 1.0))
    gain_deltas_db = [float(np.clip(float(x), -15.0, 15.0)) for x in (params.get("gain_deltas_db") or [])]

    # Parse Fundamental 2: Frequency (Pitch)
    pitch_semitones = float(np.clip(float(params.get("pitch_semitones", 0.0)), -12.0, 12.0))
    pitch_deltas_st = [float(np.clip(float(x), -12.0, 12.0)) for x in (params.get("pitch_deltas_st") or [])]

    # Parse Fundamental 3: Timbre
    formant_semitones = float(np.clip(float(params.get("formant_semitones", 0.0)), -6.0, 6.0))
    effort = float(np.clip(float(params.get("effort", 0.0)), -1.0, 1.0))
    consonants = float(np.clip(float(params.get("consonants", 0.0)), -1.0, 1.0))
    air = float(np.clip(float(params.get("air", 0.0)), -1.0, 1.0))

    y_voc = vocals_orig.copy()

    # Step A: Pitch + Formant (Vowel Openness)
    pitch_curve_st = pitch_semitones + _interp_smooth_curve(pitch_deltas_st, n_samples)
    needs_pv = bool(np.max(np.abs(pitch_curve_st)) > 1e-3 or abs(formant_semitones) > 1e-3)
    if needs_pv:
        y_voc = _phase_vocoder_pitch_formant(y_voc, pitch_curve_st, formant_semitones, LAB_SR)

    # Step B: Timbre sculpting (effort/belt grit, consonants de-ess/crisp, breath/air, upward compression)
    if any(abs(v) > 1e-3 for v in (effort, consonants, air, compression)):
        y_voc = _apply_timbre_sculpting(y_voc, effort=effort, consonants=consonants, air=air, compression=compression, sr=LAB_SR)

    # Step C: Amplitude (global gain + draggable time-varying loudness curve)
    db_curve = vocal_gain_db + _interp_smooth_curve(gain_deltas_db, n_samples)
    if np.max(np.abs(db_curve)) > 1e-3:
        amp_curve = (10.0 ** (db_curve / 20.0)).astype(np.float32)
        y_voc = y_voc * amp_curve[None, :]

    if mode == "vocals":
        out = _soft_limit(y_voc)
    else:
        out = _soft_limit(y_voc + inst_gain * inst_orig)

    return _encode_wav_bytes(out, LAB_SR)


def _soft_limit(stereo: np.ndarray) -> np.ndarray:
    """Transparent soft ceiling above 0.92 so loud vocal boosts never digital-clip harshly."""
    x = stereo.astype(np.float32, copy=False)
    thresh = 0.92
    abs_x = np.abs(x)
    over = abs_x > thresh
    if not np.any(over):
        return x
    out = x.copy()
    sign = np.sign(out[over])
    excess = (abs_x[over] - thresh) / (1.0 - thresh)
    out[over] = sign * (thresh + (1.0 - thresh) * np.tanh(excess))
    return out


def _encode_wav_bytes(stereo: np.ndarray, sample_rate: int = LAB_SR) -> bytes:
    """Encode float32 stereo (2, N) into 16-bit PCM WAV bytes in memory (< 3 ms)."""
    clipped = np.clip(stereo, -1.0, 1.0)
    pcm = (clipped.T * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
