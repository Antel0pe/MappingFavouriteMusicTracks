"""Transcribe a vocal stem into clean beat-aligned sheet music and perform it on concert flute.

Two decoupled stages:
  Stage 1 (`transcribe_vocal_to_sheet_music`):
    - Detects the song's diatonic musical scale from combined vocal + instrumental chroma.
    - Builds a 16th-note musical grid locked to `Beat This!` beat timestamps.
    - Runs Viterbi dynamic programming across 16th-note slots to pick clean, in-key
      written melody notes (eliminating vocal scoops, pitch fall-offs, and micro-wobble).
    - Splits repeated same-pitch syllables when vocal energy clearly re-articulates,
      assigns broad musical dynamics per note/phrase, and marks slurred (legato) vs.
      tongued transitions.

  Stage 2 (`perform_sheet_music_flute`):
    - Performs ONLY the clean sheet-music note list (zero raw vocal pitch/RMS jitter)
      with real-flute calibrated harmonics, seamless legato flow on slurred notes,
      crisp flute tonguing on phrase starts & repeated notes, natural breath phrasing,
      late-blooming concert vibrato on long held notes, and warm studio hall reverb.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt, stft

from vocal_to_flute import (
    SR,
    _build_concert_hall_reverb_ir,
    decode_audio_stereo,
    soft_limit,
    write_wav_stereo,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_MASK = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float64)


def midi_to_name(midi_int: int) -> str:
    pc = midi_int % 12
    octave = (midi_int // 12) - 1
    return f"{NOTE_NAMES[pc]}{octave}"


def _extract_recovered_frame_pitch_and_rms(
    vocals_stereo: np.ndarray,
    features: dict,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return 25 ms frame arrays: (t_frames, midi_raw, v_rms, s_rms, v_floor, tuning_offset)."""
    n_samples = vocals_stereo.shape[1]
    voc_mono = 0.5 * (vocals_stereo[0].astype(np.float64) + vocals_stereo[1].astype(np.float64))

    vp = features["vocal_pitch"]
    hop_s = float(vp.get("hop_s", 0.025))
    hz_crepe = np.array([np.nan if x is None else float(x) for x in vp["hz"]], dtype=np.float64)
    n_frames = len(hz_crepe)
    t_frames = np.arange(n_frames, dtype=np.float64) * hop_s

    sos_vb = butter(4, [140.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_sb = butter(4, [4500.0, 11000.0], btype="bandpass", fs=sr, output="sos")
    voc_vb = sosfiltfilt(sos_vb, voc_mono)
    voc_sb = sosfiltfilt(sos_sb, voc_mono)

    hop_samps = int(round(hop_s * sr))
    half_win = max(256, hop_samps // 2)
    v_rms = np.zeros(n_frames, dtype=np.float64)
    s_rms = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        c = i * hop_samps
        s0 = max(0, c - half_win)
        s1 = min(n_samples, c + half_win)
        if s1 > s0:
            sv = voc_vb[s0:s1]
            ss = voc_sb[s0:s1]
            v_rms[i] = math.sqrt(float(np.mean(sv * sv)) + 1e-12)
            s_rms[i] = math.sqrt(float(np.mean(ss * ss)) + 1e-12)

    crepe_valid = np.isfinite(hz_crepe) & (hz_crepe > 60.0)
    midi_crepe = np.where(crepe_valid, 69.0 + 12.0 * np.log2(np.maximum(hz_crepe, 60.0) / 440.0), np.nan)

    # Remove single-frame spikes
    for i in range(1, n_frames - 1):
        if np.isfinite(midi_crepe[i]) and np.isfinite(midi_crepe[i - 1]) and np.isfinite(midi_crepe[i + 1]):
            nb = 0.5 * (midi_crepe[i - 1] + midi_crepe[i + 1])
            if abs(midi_crepe[i] - nb) > 4.5 and abs(midi_crepe[i - 1] - midi_crepe[i + 1]) < 3.0:
                midi_crepe[i] = nb

    valid_idx = np.where(np.isfinite(midi_crepe))[0]
    midi_lo = float(np.nanpercentile(midi_crepe, 1)) - 2.0
    midi_hi = float(np.nanpercentile(midi_crepe, 99)) + 2.0
    v_p85 = float(np.percentile(v_rms[crepe_valid], 85))
    v_p15 = float(np.percentile(v_rms[crepe_valid], 15))
    v_floor = max(v_p85 * (10.0 ** (-27.0 / 20.0)), v_p15 * 0.45)

    # Recover dropout frames via anchored 4-harmonic STFT comb
    g = math.gcd(16000, sr)
    voc_16k = resample_poly(voc_mono.astype(np.float32), 16000 // g, sr // g).astype(np.float32)
    hop_16k = int(round(hop_s * 16000))
    freqs, _, Z = stft(voc_16k, fs=16000, window="hann", nperseg=2048, noverlap=2048 - hop_16k, nfft=4096)
    mag = np.abs(Z)
    df = float(freqs[1] - freqs[0])
    n_stft = mag.shape[1]

    cand_midi = np.arange(midi_lo, midi_hi + 0.05, 0.20, dtype=np.float64)
    cand_hz = 440.0 * (2.0 ** ((cand_midi - 69.0) / 12.0))
    h_weights = [1.0, 0.90, 0.60, 0.35]
    h_bins = []
    for k in range(1, 5):
        b = np.clip(cand_hz * k / df, 1.0, len(freqs) - 2.001)
        b0 = np.floor(b).astype(int)
        h_bins.append((b0, b - b0))

    guide = np.interp(np.arange(n_frames), valid_idx, midi_crepe[valid_idx])
    midi_fixed = midi_crepe.copy()
    for i in range(n_frames):
        if np.isfinite(midi_fixed[i]):
            continue
        if v_rms[i] < v_floor or v_rms[i] < 1.05 * s_rms[i]:
            continue
        si = min(n_stft - 1, i)
        log_spec = np.log1p(mag[:, si] * 25.0)
        score = np.zeros_like(cand_midi)
        for w, (b0, bf) in zip(h_weights, h_bins):
            score += w * ((1.0 - bf) * log_spec[b0] + bf * log_spec[b0 + 1])
        nearest = int(np.min(np.abs(valid_idx - i)))
        sigma_st = 3.8 if nearest <= 14 else 6.5
        prior = np.exp(-0.5 * ((cand_midi - guide[i]) / sigma_st) ** 2)
        best = int(np.argmax(score * (0.35 + 0.65 * prior)))
        if float(score[best]) > float(np.median(score)) * 1.18:
            midi_fixed[i] = float(cand_midi[best])

    valid_all = np.isfinite(midi_fixed)
    tuning_offset = float(np.clip(np.median(midi_fixed[valid_all] - np.round(midi_fixed[valid_all])), -0.25, 0.25))
    return t_frames, midi_fixed, v_rms, s_rms, v_floor, tuning_offset


def _detect_song_scale(
    midi_frames: np.ndarray,
    v_rms: np.ndarray,
    inst_stereo: np.ndarray,
    tuning_offset: float,
    sr: int = SR,
) -> tuple[int, set[int], str]:
    """Detect diatonic major/natural-minor scale from combined vocal + instrumental chroma."""
    # Vocal energy-weighted pitch-class histogram
    valid = np.isfinite(midi_frames)
    pcs_v = np.mod(np.round(midi_frames[valid] - tuning_offset).astype(int), 12)
    voc_hist = np.bincount(pcs_v, weights=v_rms[valid], minlength=12).astype(np.float64)
    voc_hist /= voc_hist.sum() + 1e-12

    # Instrumental harmonic chroma (80-2000 Hz)
    inst_mono = 0.5 * (inst_stereo[0].astype(np.float32) + inst_stereo[1].astype(np.float32))
    g = math.gcd(22050, sr)
    inst_22k = resample_poly(inst_mono, 22050 // g, sr // g).astype(np.float32)
    freqs, _, Z = stft(inst_22k, fs=22050, nperseg=4096, noverlap=2048)
    mag = np.abs(Z).mean(axis=1)
    band = (freqs >= 80.0) & (freqs <= 2000.0)
    f_b = freqs[band]
    m_b = mag[band]
    pcs_i = np.mod(np.round(69.0 + 12.0 * np.log2(f_b / 440.0) - tuning_offset).astype(int), 12)
    inst_hist = np.bincount(pcs_i, weights=m_b, minlength=12).astype(np.float64)
    inst_hist /= inst_hist.sum() + 1e-12

    combined = 0.58 * voc_hist + 0.42 * inst_hist
    best_root = 0
    best_score = -1.0
    for root in range(12):
        mask = np.roll(MAJOR_MASK, root)
        score = float(np.sum(combined * mask))
        if score > best_score:
            best_score = score
            best_root = root

    scale_pcs = {int((best_root + offset) % 12) for offset in (0, 2, 4, 5, 7, 9, 11)}
    scale_name = f"{NOTE_NAMES[best_root]} major / {NOTE_NAMES[(best_root + 9) % 12]} minor"
    return best_root, scale_pcs, scale_name


def _build_sixteenth_grid(beat_times: np.ndarray, dur_s: float) -> np.ndarray:
    """Build sorted 16th-note slot boundary timestamps covering [0, dur_s]."""
    bt = np.asarray(beat_times, dtype=np.float64)
    bt = bt[(bt >= 0.0) & (bt <= dur_s)]
    if bt.size < 4:
        return np.arange(0.0, dur_s + 0.01, 0.135, dtype=np.float64)

    ibis = np.diff(bt)
    med_ibi = float(np.median(ibis[(ibis >= 0.25) & (ibis <= 1.2)])) if ibis.size else 0.55

    # Extrapolate beats backwards to 0 and forwards to dur_s
    pre = []
    t = float(bt[0]) - med_ibi
    while t > 0.0:
        pre.append(t)
        t -= med_ibi
    pre.reverse()

    post = []
    t = float(bt[-1]) + med_ibi
    while t < dur_s:
        post.append(t)
        t += med_ibi

    all_beats = np.concatenate([[0.0], pre, bt, post, [dur_s]])
    all_beats = np.unique(np.clip(all_beats, 0.0, dur_s))

    # Subdivide every beat interval into 16th-note slots (4 per normal beat)
    edges = [0.0]
    for a, b in zip(all_beats[:-1], all_beats[1:]):
        span = b - a
        if span < 0.04:
            continue
        n_sub = max(1, int(round(4.0 * span / med_ibi)))
        sub_pts = np.linspace(a, b, n_sub + 1)[1:]
        edges.extend(sub_pts.tolist())
    return np.asarray(edges, dtype=np.float64)


def transcribe_vocal_to_sheet_music(
    vocals_stereo: np.ndarray,
    inst_stereo: np.ndarray,
    features: dict,
    sr: int = SR,
    semitone_shift: int = 12,
) -> dict[str, object]:
    """Transcribe raw vocal stem + beats into clean, beat-locked, scale-aware sheet music notes."""
    dur_s = vocals_stereo.shape[1] / sr
    t_frames, midi_raw, v_rms, s_rms, v_floor, tuning_offset = _extract_recovered_frame_pitch_and_rms(
        vocals_stereo, features, sr=sr
    )
    root_pc, scale_pcs, scale_name = _detect_song_scale(midi_raw, v_rms, inst_stereo, tuning_offset, sr=sr)

    beat_times = np.asarray((features.get("beats") or {}).get("beat_times") or [], dtype=np.float64)
    edges = _build_sixteenth_grid(beat_times, dur_s)
    n_slots = len(edges) - 1

    # Candidate written MIDI pitches spanning the singer's vocal range
    valid_m = midi_raw[np.isfinite(midi_raw)]
    m_min = int(math.floor(float(np.percentile(valid_m, 1)))) - 1
    m_max = int(math.ceil(float(np.percentile(valid_m, 99)))) + 1
    cand_notes = np.arange(m_min, m_max + 1, dtype=int)
    n_cand = len(cand_notes)
    in_scale = np.array([(int(m) % 12) in scale_pcs for m in cand_notes], dtype=bool)

    # Reference vocal loudness for musical dynamic scaling (0.25..1.0)
    active_rms = v_rms[np.isfinite(midi_raw)]
    rms_p10 = float(np.percentile(active_rms, 10))
    rms_p92 = float(np.percentile(active_rms, 92))

    # Summarize every 16th-note slot
    slot_active = np.zeros(n_slots, dtype=bool)
    slot_rms = np.zeros(n_slots, dtype=np.float64)
    slot_min_rms = np.zeros(n_slots, dtype=np.float64)
    slot_obs_cost = np.full((n_slots, n_cand), 0.0, dtype=np.float64)
    slot_reartic = np.zeros(n_slots, dtype=bool)

    for s in range(n_slots):
        t0, t1 = edges[s], edges[s + 1]
        mask = (t_frames >= t0) & (t_frames < t1)
        if not np.any(mask):
            continue
        rm = v_rms[mask]
        sm = s_rms[mask]
        mm = midi_raw[mask]
        slot_rms[s] = float(np.median(rm))
        slot_min_rms[s] = float(np.min(rm))

        voiced_f = np.isfinite(mm) & (rm >= v_floor * 0.80) & (rm >= 0.85 * sm)
        if np.sum(voiced_f) >= max(1, int(math.ceil(0.42 * len(rm)))):
            slot_active[s] = True
            vm = mm[voiced_f] - tuning_offset
            vw = rm[voiced_f]
            vw = vw / (float(np.sum(vw)) + 1e-12)
            # Energy-weighted robust L1/Huber distance to every candidate written note
            diffs = np.abs(vm[:, None] - cand_notes[None, :])
            huber = np.where(diffs < 1.0, 0.5 * diffs * diffs, diffs - 0.5)
            cost = np.sum(vw[:, None] * huber, axis=0)
            # Out-of-scale penalty: only choose an accidental if the singer genuinely holds it dead-on!
            cost += np.where(in_scale, 0.0, 0.42)
            slot_obs_cost[s] = cost

    # Detect genuine repeated-syllable re-articulations across active slots:
    # Look for a clean vocal envelope dip (at boundary between slots s-1 and s) followed by a fresh vowel rise
    for s in range(1, n_slots):
        if not (slot_active[s - 1] and slot_active[s]):
            continue
        t_bnd = edges[s]
        win_dip = (t_frames >= t_bnd - 0.055) & (t_frames <= t_bnd + 0.040)
        win_prev = (t_frames >= edges[s - 1]) & (t_frames < t_bnd - 0.025)
        win_next = (t_frames >= t_bnd + 0.020) & (t_frames < edges[s + 1])
        if np.any(win_dip) and np.any(win_prev) and np.any(win_next):
            dip_val = float(np.min(v_rms[win_dip]))
            prev_pk = float(np.max(v_rms[win_prev]))
            next_pk = float(np.max(v_rms[win_next]))
            # Clear syllable dip (> 3.8 dB drop below BOTH neighboring peaks)
            if dip_val < 0.64 * min(prev_pk, next_pk):
                slot_reartic[s] = True

    # Bridge isolated 1-slot gaps ONLY if energy stayed audible (prevents chopping fast legato phrases)
    for s in range(1, n_slots - 1):
        if not slot_active[s] and slot_active[s - 1] and slot_active[s + 1]:
            if slot_rms[s] > v_floor * 0.65:
                slot_active[s] = True
                slot_obs_cost[s] = 0.5 * (slot_obs_cost[s - 1] + slot_obs_cost[s + 1])
                slot_reartic[s + 1] = True

    # Viterbi dynamic programming inside each contiguous sung phrase!
    # Transition cost rewards holding a steady written note rather than wobbling on micro-swings.
    jump_mat = np.abs(cand_notes[:, None] - cand_notes[None, :]).astype(np.float64)
    trans_cost = np.where(
        jump_mat == 0,
        0.0,
        0.48 + 0.045 * np.minimum(jump_mat, 12.0) + 0.25 * np.maximum(0.0, jump_mat - 8.0),
    )

    slot_midi = np.full(n_slots, -1, dtype=int)
    phrase_spans: list[tuple[int, int]] = []
    i = 0
    while i < n_slots:
        if not slot_active[i]:
            i += 1
            continue
        j = i
        while j < n_slots and slot_active[j]:
            j += 1
        # Drop tiny isolated 1-slot noise blips (< 150 ms surrounded by silence)
        if j - i == 1 and (edges[j] - edges[i]) < 0.16 and slot_rms[i] < rms_p10 * 1.3:
            slot_active[i] = False
            i = j
            continue

        phrase_spans.append((i, j))
        L = j - i
        dp = np.zeros((L, n_cand), dtype=np.float64)
        ptr = np.zeros((L, n_cand), dtype=int)
        dp[0] = slot_obs_cost[i]
        for t in range(1, L):
            scores = dp[t - 1][:, None] + trans_cost
            best_prev = np.argmin(scores, axis=0)
            ptr[t] = best_prev
            dp[t] = scores[best_prev, np.arange(n_cand)] + slot_obs_cost[i + t]

        path = np.zeros(L, dtype=int)
        path[-1] = int(np.argmin(dp[-1]))
        for t in range(L - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        slot_midi[i:j] = cand_notes[path]
        i = j

    # Convert Viterbi slot paths into clean written sheet-music notes with musical dynamics & phrasing
    med_ibi = float(np.median(np.diff(beat_times))) if beat_times.size >= 2 else 0.55
    notes: list[dict[str, object]] = []

    for p_id, (p_s, p_e) in enumerate(phrase_spans):
        # Broad phrase loudness (musical dynamic baseline for this phrase)
        p_rms_med = float(np.median(slot_rms[p_s:p_e]))
        p_dyn = float(np.clip((p_rms_med - rms_p10 * 0.6) / max(rms_p92 - rms_p10 * 0.6, 1e-5), 0.22, 1.0))

        # Split phrase into individual notes whenever pitch changes OR a clear syllable re-articulation occurs
        phrase_notes: list[dict[str, object]] = []
        s = p_s
        while s < p_e:
            m_note = int(slot_midi[s])
            e = s + 1
            while e < p_e and int(slot_midi[e]) == m_note and not slot_reartic[e]:
                e += 1

            t_start = float(edges[s])
            t_end = float(edges[e])
            n_rms = float(np.median(slot_rms[s:e]))
            n_dyn_raw = float(np.clip((n_rms - rms_p10 * 0.6) / max(rms_p92 - rms_p10 * 0.6, 1e-5), 0.22, 1.0))
            # Smoothly blend note dynamic with broad phrase dynamic (prevents choppy loudness jumps!)
            dynamic = 0.55 * n_dyn_raw + 0.45 * p_dyn

            midi_out = m_note + int(semitone_shift)
            phrase_notes.append(
                {
                    "start_s": round(t_start, 4),
                    "end_s": round(t_end, 4),
                    "duration_beats": round((t_end - t_start) / max(med_ibi, 0.2), 3),
                    "midi": midi_out,
                    "note_name": midi_to_name(midi_out),
                    "dynamic": round(dynamic, 3),
                    "phrase_id": p_id,
                    "reartic_start": bool(s > p_s and slot_reartic[s]),
                }
            )
            s = e

        # Assign expressive flute articulation & legato slurring between notes in the same phrase:
        # - Adjacent notes with different pitch within <= 7 semitones and no deep breath break -> SLURRED (flowing!)
        # - Phrase start, same-pitch repeat, wide leap (>7 st), or deep syllable dip -> TONGUED
        for idx_n, note in enumerate(phrase_notes):
            if idx_n == 0:
                note["articulation"] = "phrase_start"
            else:
                prev = phrase_notes[idx_n - 1]
                same_pitch = note["midi"] == prev["midi"]
                wide_leap = abs(int(note["midi"]) - int(prev["midi"])) > 7
                if same_pitch or wide_leap or note["reartic_start"]:
                    note["articulation"] = "tongue"
                else:
                    note["articulation"] = "slur"

            if idx_n + 1 < len(phrase_notes):
                nxt = phrase_notes[idx_n + 1]
                nxt_same = nxt["midi"] == note["midi"]
                nxt_wide = abs(int(nxt["midi"]) - int(note["midi"])) > 7
                note["slur_to_next"] = bool((not nxt_same) and (not nxt_wide) and (not nxt["reartic_start"]))
            else:
                note["slur_to_next"] = False
            note.pop("reartic_start", None)

        notes.extend(phrase_notes)

    return {
        "scale": scale_name,
        "tuning_offset_cents": round(100.0 * tuning_offset, 1),
        "semitone_shift": int(semitone_shift),
        "bpm": round(60.0 / max(med_ibi, 0.2), 1),
        "duration_s": round(dur_s, 3),
        "num_phrases": len(phrase_spans),
        "num_notes": len(notes),
        "notes": notes,
    }


def perform_sheet_music_flute(
    sheet: dict,
    vocals_stereo: np.ndarray,
    sr: int = SR,
    legato_glide_ms: float = 36.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Perform a transcribed sheet-music note list as an expressive studio concert flutist."""
    n_samples = vocals_stereo.shape[1]
    notes = sheet["notes"]
    tuning_st = float(sheet.get("tuning_offset_cents", 0.0)) / 100.0
    semitone_shift = int(sheet.get("semitone_shift", 12))

    # Build clean musical pitch, breath envelope, tonguing chiff, and note-hold curves purely from sheet music!
    midi_curve = np.full(n_samples, 69.0, dtype=np.float64)
    env_curve = np.zeros(n_samples, dtype=np.float64)
    chiff_curve = np.zeros(n_samples, dtype=np.float64)
    hold_sec = np.zeros(n_samples, dtype=np.float64)

    if not notes:
        return np.zeros((2, n_samples), dtype=np.float32), {"num_notes": 0}

    # Initialize pitch curve with piecewise constant note pitches (holding across rests so tails never bend!)
    first_m = float(notes[0]["midi"]) + tuning_st
    midi_curve[:] = first_m
    for idx_n, note in enumerate(notes):
        s0 = max(0, min(n_samples - 1, int(round(float(note["start_s"]) * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round(float(note["end_s"]) * sr))))
        m_val = float(note["midi"]) + tuning_st
        midi_curve[s0:s1] = m_val

        # Extend pitch into trailing silence up to the midpoint before the next note (for reverb/decay stability)
        if idx_n + 1 < len(notes):
            nxt_s0 = max(s1, min(n_samples, int(round(float(notes[idx_n + 1]["start_s"]) * sr))))
            if nxt_s0 > s1:
                mid = (s1 + nxt_s0) // 2
                midi_curve[s1:mid] = m_val
                midi_curve[mid:nxt_s0] = float(notes[idx_n + 1]["midi"]) + tuning_st
        else:
            midi_curve[s1:] = m_val

    # Apply smooth musical S-curve legato transitions between consecutive notes:
    # - Slurred notes flow over `legato_glide_ms` (~36 ms: liquid, expressive flute slur!)
    # - Tongued notes switch crisply in ~14 ms right inside the tonguing dip
    for idx_n in range(len(notes) - 1):
        cur = notes[idx_n]
        nxt = notes[idx_n + 1]
        if int(cur["midi"]) == int(nxt["midi"]):
            continue
        gap_s = float(nxt["start_s"]) - float(cur["end_s"])
        if gap_s > 0.04:
            continue
        bnd = max(1, min(n_samples - 1, int(round(float(nxt["start_s"]) * sr))))
        trans_ms = legato_glide_ms if cur.get("slur_to_next") else 14.0
        half = max(16, int(round(0.5 * trans_ms * 0.001 * sr)))
        a = max(0, bnd - half)
        b = min(n_samples, bnd + half)
        if b > a + 2:
            u = np.linspace(0.0, 1.0, b - a)
            s_curve = 0.5 * (1.0 - np.cos(np.pi * u))
            m1 = float(cur["midi"]) + tuning_st
            m2 = float(nxt["midi"]) + tuning_st
            midi_curve[a:b] = m1 + (m2 - m1) * s_curve

    # Build clean, expressive breath envelope per note & per phrase (ZERO raw vocal jitter!)
    for idx_n, note in enumerate(notes):
        s0 = max(0, min(n_samples - 1, int(round(float(note["start_s"]) * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round(float(note["end_s"]) * sr))))
        L = s1 - s0
        dur = L / sr
        dyn = float(note["dynamic"])
        art = str(note.get("articulation", "tongue"))
        slur_out = bool(note.get("slur_to_next", False))

        # Subtle human musical phrasing curve (gentle breath swell on medium/long notes)
        t_local = np.arange(L, dtype=np.float64) / sr
        if dur >= 0.35:
            # Gentle messa di voce: slight bloom to +7% around 40% of note, subtle warmth toward end
            shape = 1.0 + 0.07 * np.sin(np.pi * np.clip(t_local / dur, 0.0, 1.0))
        else:
            shape = np.ones(L, dtype=np.float64)

        note_env = dyn * shape

        # Note entry shaping:
        if art == "phrase_start":
            # Silky 28 ms concert flute breath attack + gentle tonguing chiff
            att = min(L, int(round(0.028 * sr)))
            if att > 1:
                note_env[:att] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att)))
            c_len = min(L, int(round(0.032 * sr)))
            if c_len > 2:
                chiff_curve[s0 : s0 + c_len] = np.maximum(
                    chiff_curve[s0 : s0 + c_len],
                    dyn * np.sin(np.pi * np.linspace(0.0, 1.0, c_len)),
                )
        elif art == "tongue":
            # Crisp, musical "du-" tonguing re-articulation (brief dip to 32%, smooth 18 ms rise)
            att = min(L, int(round(0.018 * sr)))
            if att > 1:
                note_env[:att] *= 0.32 + 0.68 * (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att))))
            c_len = min(L, int(round(0.024 * sr)))
            if c_len > 2:
                chiff_curve[s0 : s0 + c_len] = np.maximum(
                    chiff_curve[s0 : s0 + c_len],
                    0.75 * dyn * np.sin(np.pi * np.linspace(0.0, 1.0, c_len)),
                )
        else:
            # SLURRED LEGATO ENTRY: zero gap! Smoothly crossfade dynamic from previous note over 24 ms!
            prev_dyn = float(notes[idx_n - 1]["dynamic"]) if idx_n > 0 else dyn
            blend = min(L, int(round(0.024 * sr)))
            if blend > 1:
                u = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, blend)))
                note_env[:blend] = prev_dyn * (1.0 - u) + note_env[:blend] * u

        # Note exit shaping:
        if not slur_out:
            # Check if phrase ends into a rest vs. tongued next note
            has_rest_after = (idx_n + 1 >= len(notes)) or (float(notes[idx_n + 1]["start_s"]) - float(note["end_s"]) > 0.04)
            if has_rest_after:
                # Graceful breath taper at phrase end (45 ms inside + 45 ms gentle tail into rest!)
                rel_in = min(L // 2, int(round(0.045 * sr)))
                if rel_in > 1:
                    note_env[-rel_in:] *= 0.55 + 0.45 * np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, rel_in))
                # Soft 55 ms tail decaying cleanly to 0 after note end (capped before next note)
                max_tail = int(round(0.055 * sr))
                if idx_n + 1 < len(notes):
                    nxt_s0 = max(s1, int(round(float(notes[idx_n + 1]["start_s"]) * sr)))
                    max_tail = min(max_tail, max(0, nxt_s0 - s1))
                if max_tail > 4:
                    end_val = float(note_env[-1])
                    tail = end_val * (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, max_tail))))
                    env_curve[s1 : s1 + max_tail] = np.maximum(env_curve[s1 : s1 + max_tail], tail)
            else:
                # Tiny 12 ms pre-tongue breath taper into next tongued note
                taper = min(L // 3, int(round(0.012 * sr)))
                if taper > 1:
                    note_env[-taper:] *= 1.0 - 0.55 * (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, taper))))

        env_curve[s0:s1] = np.maximum(env_curve[s0:s1], note_env)

        # Record steady hold time within each note for warm concert vibrato on long held notes (>260 ms)
        hold_sec[s0:s1] = t_local

    # Gentle 4 ms polish on envelope to guarantee zero discontinuities
    env_curve = gaussian_filter1d(env_curve, sigma=int(round(0.004 * sr)))
    p_norm = np.clip(env_curve / max(float(np.percentile(env_curve[env_curve > 0.05], 92)) if np.any(env_curve > 0.05) else 1.0, 1e-5), 0.0, 1.2)

    # Late-blooming concert flute vibrato ONLY on long sustained notes (>260 ms held steady)
    t_sec = np.arange(n_samples, dtype=np.float64) / sr
    vib_depth = np.clip((hold_sec - 0.24) / 0.32, 0.0, 1.0)
    vib_depth = gaussian_filter1d(vib_depth, sigma=int(round(0.030 * sr)))
    vib_lfo = np.sin(2.0 * np.pi * 4.95 * t_sec + 0.35 * np.sin(2.0 * np.pi * 0.25 * t_sec))

    f0_base = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    f0_vib = f0_base * (2.0 ** ((12.0 * vib_depth * vib_lfo) / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(f0_vib / sr, dtype=np.float64)

    # Real concert flute harmonic profile (calibrated to real human flute cover)
    w_low = np.clip((68.0 - midi_curve) / 14.0, 0.0, 1.0)
    w_high = np.clip((midi_curve - 81.0) / 12.0, 0.0, 1.0)
    w_mid = np.clip(1.0 - w_low - w_high, 0.0, 1.0)

    p = p_norm
    p2 = p * p
    h_amps = [
        1.00 * (w_low + w_mid + w_high),
        (0.36 + 0.18 * p) * w_low + (0.14 + 0.16 * p) * w_mid + (0.09 + 0.10 * p) * w_high + 0.06 * chiff_curve,
        (0.14 + 0.12 * p) * w_low + (0.055 + 0.075 * p) * w_mid + (0.025 + 0.040 * p) * w_high + 0.03 * chiff_curve,
        (0.05 + 0.06 * p2) * w_low + (0.016 + 0.028 * p2) * w_mid + (0.006 + 0.012 * p2) * w_high,
        (0.018 + 0.025 * p2) * w_low + (0.005 + 0.010 * p2) * w_mid,
    ]

    phase_offsets = [0.0, 0.22, 0.95, 1.80, 0.55]
    nyq_limit = 0.44 * sr
    tone = np.zeros(n_samples, dtype=np.float64)
    for k_idx, (amp_k, phi0) in enumerate(zip(h_amps, phase_offsets), start=1):
        aa = np.clip((nyq_limit - k_idx * f0_vib) / 1800.0, 0.0, 1.0)
        tone += (amp_k * aa) * np.sin(k_idx * phase + phi0)

    h_energy = np.sqrt(sum(a * a for a in h_amps) * 0.5 + 1e-12)
    tone = tone / h_energy

    # Soft silky embouchure breath + delicate flute tonguing chiff
    rng = np.random.default_rng(seed)
    sos_air = butter(2, [1900.0, 8200.0], btype="bandpass", fs=sr, output="sos")
    breath_air = sosfiltfilt(sos_air, rng.standard_normal(n_samples))
    breath_air /= float(np.std(breath_air)) + 1e-8

    sos_chiff = butter(2, [2200.0, 6800.0], btype="bandpass", fs=sr, output="sos")
    chiff_air = sosfiltfilt(sos_chiff, rng.standard_normal(n_samples))
    chiff_air /= float(np.std(chiff_air)) + 1e-8

    env_vib = env_curve * (1.0 + 0.04 * vib_depth * vib_lfo)
    dry = (tone + (0.025 + 0.020 * p) * breath_air + 0.085 * chiff_curve * chiff_air) * env_vib

    # Clean acoustic shaping
    sos_hp = butter(2, 180.0 if semitone_shift >= 12 else 135.0, btype="highpass", fs=sr, output="sos")
    sos_lp = butter(2, 13500.0, btype="lowpass", fs=sr, output="sos")
    dry = sosfiltfilt(sos_hp, dry)
    dry = sosfiltfilt(sos_lp, dry)

    if np.any(midi_curve > 84.0):
        dry *= 1.0 - 0.24 * np.clip((midi_curve - 85.0) / 11.0, 0.0, 1.0)

    # Match active mid-band loudness to original vocal stem
    voc_mono = 0.5 * (vocals_stereo[0].astype(np.float64) + vocals_stereo[1].astype(np.float64))
    sos_match = butter(3, [180.0, 5000.0], btype="bandpass", fs=sr, output="sos")
    voc_mid = sosfiltfilt(sos_match, voc_mono)
    flu_mid = sosfiltfilt(sos_match, dry)

    active_mask = env_curve > 0.08
    voc_active_rms = float(np.sqrt(np.mean(voc_mid[active_mask] ** 2) + 1e-12)) if np.any(active_mask) else 0.1
    flu_active_rms = float(np.sqrt(np.mean(flu_mid[active_mask] ** 2) + 1e-12)) if np.any(active_mask) else 0.1

    pres_db = 1.6 if semitone_shift <= 3 else (0.7 if semitone_shift <= 15 else -2.0)
    dry *= (voc_active_rms / max(flu_active_rms, 1e-6)) * (10.0 ** (pres_db / 20.0))

    # Warm concert-hall reverb (1.2 s) so notes bloom & ring like a real studio flute cover
    ir_l, ir_r = _build_concert_hall_reverb_ir(sr=sr, decay_s=1.20, seed=seed + 101)
    wet_l = fftconvolve(dry, ir_l, mode="full")[:n_samples]
    wet_r = fftconvolve(dry, ir_r, mode="full")[:n_samples]

    wet_mix = 0.26
    flute_stereo = np.vstack([dry + wet_mix * wet_l, dry + wet_mix * wet_r]).astype(np.float32)

    slurred = sum(1 for n in notes if n.get("slur_to_next"))
    stats = {
        "scale": sheet["scale"],
        "num_phrases": sheet["num_phrases"],
        "num_notes": len(notes),
        "slurred_pct": round(100.0 * slurred / max(1, len(notes)), 1),
        "med_note_beats": round(float(np.median([n["duration_beats"] for n in notes])), 2),
        "voc_active_rms": round(voc_active_rms, 4),
        "flute_active_rms": round(float(np.sqrt(np.mean((0.5 * (flute_stereo[0] + flute_stereo[1]))[active_mask] ** 2))), 4),
    }
    return flute_stereo, stats


def render_sheet_music_flute_for_track(
    track_id: str,
    slug: str,
    data_dir: Path = Path("data"),
    out_dir: Path = Path("projects/flute_vocal_swap"),
    semitone_shift: int = 12,
    legato_glide_ms: float = 36.0,
) -> dict[str, object]:
    """Transcribe vocal to sheet music JSON and render concert flute + mix WAVs."""
    stems_dir = data_dir / "stems" / track_id
    feat_path = data_dir / "features" / f"{track_id}.json"

    vocals = decode_audio_stereo(stems_dir / "vocals.opus", SR)
    inst = decode_audio_stereo(stems_dir / "instrumental.opus", SR)
    n = min(vocals.shape[1], inst.shape[1])
    vocals, inst = vocals[:, :n], inst[:, :n]
    features = json.loads(feat_path.read_text(encoding="utf-8"))

    sheet = transcribe_vocal_to_sheet_music(vocals, inst, features, sr=SR, semitone_shift=semitone_shift)
    flute, stats = perform_sheet_music_flute(sheet, vocals, sr=SR, legato_glide_ms=legato_glide_ms)

    orig_mix = vocals + inst
    orig_rms = float(np.sqrt(np.mean(orig_mix.astype(np.float64) ** 2) + 1e-12))
    scale = min(0.88 / max(float(np.max(np.abs(orig_mix))), 1e-6), 0.24 / max(orig_rms, 1e-6))

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_sheet_oct{semitone_shift // 12:+d}" if semitone_shift != 0 else "_sheet_exact"
    sheet_path = out_dir / f"{slug}{suffix}.json"
    mix_path = out_dir / f"{slug}_flute_mix{suffix}.wav"
    only_path = out_dir / f"{slug}_flute_only{suffix}.wav"

    sheet_path.write_text(json.dumps(sheet, indent=2) + "\n", encoding="utf-8")
    write_wav_stereo(mix_path, soft_limit((flute + inst) * scale), SR)
    write_wav_stereo(only_path, soft_limit(flute * scale), SR)

    return {
        "slug": slug,
        "semitone_shift": semitone_shift,
        "stats": stats,
        "sheet_path": str(sheet_path),
        "mix_path": str(mix_path),
        "only_path": str(only_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe vocal to sheet music and perform on concert flute.")
    parser.add_argument("--track-id", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--semitones", type=int, default=12)
    parser.add_argument("--legato-ms", type=float, default=36.0)
    args = parser.parse_args()
    res = render_sheet_music_flute_for_track(
        args.track_id, args.slug, semitone_shift=args.semitones, legato_glide_ms=args.legato_ms
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
