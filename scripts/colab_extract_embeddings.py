"""Standalone mirror of notebooks/colab_extract_embeddings.ipynb for google-colab-cli."""

from __future__ import annotations

import gc
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

# Install runtime dependencies (skip nnAudio — unused for inference)
subprocess.run(["apt-get", "-qq", "update"], check=False)
subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg"], check=True)
subprocess.run(["pip", "install", "-q", "transformers", "torchaudio", "librosa", "soundfile", "muq", "tqdm"], check=True)

import numpy as np
import torch
from tqdm.auto import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU", flush=True)

DRIVE_MODE = False
CONTENT_TAR = Path("/content/audio.tar")
CONTENT_AUDIO = Path("/content/audio")
EMB_ROOT = Path("/content/embeddings")

if CONTENT_TAR.exists() and not any(CONTENT_AUDIO.glob("*.opus")):
    print(f"Extracting {CONTENT_TAR} -> /content ...", flush=True)
    with tarfile.open(CONTENT_TAR, "r:*") as tf:
        tf.extractall("/content")

if CONTENT_AUDIO.exists() and any(CONTENT_AUDIO.iterdir()):
    AUDIO_DIR = CONTENT_AUDIO
    print(f"Using local VM audio directory: {AUDIO_DIR}", flush=True)
else:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    DRIVE_MODE = True
    drive_root = Path("/content/drive/MyDrive/MappingMusicTaste")
    drive_tar = drive_root / "audio.tar"
    if drive_tar.exists():
        print(f"Extracting {drive_tar} -> /content ...", flush=True)
        with tarfile.open(drive_tar, "r:*") as tf:
            tf.extractall("/content")
        AUDIO_DIR = CONTENT_AUDIO
    else:
        AUDIO_DIR = drive_root / "audio"
    print(f"Using Google Drive mode (audio={AUDIO_DIR})", flush=True)

EMB_ROOT.mkdir(parents=True, exist_ok=True)
audio_files = sorted(
    list(AUDIO_DIR.glob("*.opus"))
    + list(AUDIO_DIR.glob("*.m4a"))
    + list(AUDIO_DIR.glob("*.mp3"))
    + list(AUDIO_DIR.glob("*.wav"))
)
print(f"Found {len(audio_files)} audio files in {AUDIO_DIR}", flush=True)
assert len(audio_files) > 0, f"No audio files found in {AUDIO_DIR}"


def decode_mono(audio_path: Path, sr: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    if arr.size == 0:
        raise RuntimeError(f"Empty audio decoded from {audio_path}")
    return arr


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def slice_nonoverlap(audio: np.ndarray, sr: int, win_s: float = 10.0, min_tail_s: float = 3.0):
    wlen, mtail = int(round(win_s * sr)), int(round(min_tail_s * sr))
    wins, starts = [], []
    pos = 0
    while pos + wlen <= len(audio):
        wins.append(audio[pos : pos + wlen])
        starts.append(pos / sr)
        pos += wlen
    rem = len(audio) - pos
    if rem >= mtail or not wins:
        pad = np.zeros(wlen, dtype=np.float32)
        pad[:rem] = audio[pos:]
        wins.append(pad)
        starts.append(pos / sr)
    return wins, np.asarray(starts, dtype=np.float32)


def save_npz(out_path: Path, win_emb: np.ndarray, starts_s: np.ndarray, duration_s: float, model_id: str) -> None:
    win_emb = np.asarray(win_emb, dtype=np.float32)
    if not np.all(np.isfinite(win_emb)):
        raise RuntimeError(f"Non-finite window embeddings for {out_path}")
    win_emb = l2_norm(win_emb, axis=1)
    song_mean = l2_norm(win_emb.mean(axis=0), axis=0).astype(np.float32)
    if not np.all(np.isfinite(song_mean)):
        raise RuntimeError(f"Non-finite song_mean for {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        window_embeddings=win_emb.astype(np.float32),
        window_starts_s=starts_s.astype(np.float32),
        song_mean=song_mean,
        song_max=win_emb.max(axis=0).astype(np.float32),
        song_std=win_emb.std(axis=0).astype(np.float32),
        duration_s=np.asarray(duration_s, dtype=np.float32),
        model_id=np.asarray(model_id),
    )
    tmp_path.replace(out_path)


# 1) m-a-p/MERT-v1-330M (1024-D, hooked encoder layers 4..13)
MERT_ID = "m-a-p/MERT-v1-330M"
MERT_OUT = EMB_ROOT / "mert_v1_330m"
MERT_SR = 24000
MERT_BS = 4

if len(list(MERT_OUT.glob("*.npz"))) >= len(audio_files):
    print(f"MERT-v1-330M already complete ({len(list(MERT_OUT.glob('*.npz')))}/{len(audio_files)}), skipping load!", flush=True)
else:
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    t0 = time.time()
    mert_proc = Wav2Vec2FeatureExtractor.from_pretrained(MERT_ID, trust_remote_code=True)
    mert_model = AutoModel.from_pretrained(MERT_ID, trust_remote_code=True).to(DEVICE).eval()
    print(f"Loaded {MERT_ID} ({len(mert_model.encoder.layers)} layers) in {time.time()-t0:.1f}s", flush=True)

    def mert_embed_batch(batch_wins):
        inp = mert_proc(batch_wins, sampling_rate=MERT_SR, return_tensors="pt", padding=True)
        inp = {k: v.to(DEVICE) for k, v in inp.items()}
        layer_outs = []
        hooks = [
            lyr.register_forward_hook(lambda _m, _i, o: layer_outs.append((o[0] if isinstance(o, tuple) else o).detach()))
            for lyr in mert_model.encoder.layers
        ]
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda"), dtype=torch.float16):
                _ = mert_model(**inp)
        finally:
            for h in hooks:
                h.remove()
        assert len(layer_outs) >= 14, f"Expected >=14 MERT layers, got {len(layer_outs)}"
        hs = torch.stack(layer_outs[4:14], dim=0).float()
        return hs.mean(dim=0).mean(dim=1).cpu().numpy()

    sample_a1 = decode_mono(audio_files[0], MERT_SR)
    sample_a2 = decode_mono(audio_files[1], MERT_SR)
    s_clip1 = sample_a1[len(sample_a1) // 3 : len(sample_a1) // 3 + 10 * MERT_SR]
    s_clip2 = sample_a2[len(sample_a2) // 3 : len(sample_a2) // 3 + 10 * MERT_SR]
    noise = np.random.RandomState(0).randn(10 * MERT_SR).astype(np.float32) * 0.2
    sc_emb = l2_norm(mert_embed_batch([s_clip1, s_clip2, noise]), axis=1)
    cos_ss = float(sc_emb[0] @ sc_emb[1])
    cos_sn = float(sc_emb[0] @ sc_emb[2])
    print(f"[sanity:mert330m] dim={sc_emb.shape[1]}, cos(s1,s2)={cos_ss:.3f}, cos(s1,noise)={cos_sn:.3f}, gap={cos_ss-cos_sn:+.3f}", flush=True)
    assert sc_emb.shape[1] == 1024 and np.all(np.isfinite(sc_emb))
    assert (cos_ss - cos_sn) > 0.08, f"MERT-330M separation too low: gap={cos_ss-cos_sn:+.3f}"

    t_m0 = time.time()
    mert_ok, mert_cached, mert_err = 0, 0, []
    for idx, fp in enumerate(tqdm(audio_files, desc="MERT-v1-330M"), 1):
        op = MERT_OUT / f"{fp.stem}.npz"
        if op.exists():
            mert_cached += 1
            continue
        try:
            audio = decode_mono(fp, MERT_SR)
            wins, starts = slice_nonoverlap(audio, MERT_SR, win_s=10.0)
            chunks = [mert_embed_batch(wins[i : i + MERT_BS]) for i in range(0, len(wins), MERT_BS)]
            save_npz(op, np.concatenate(chunks, axis=0), starts, len(audio) / MERT_SR, MERT_ID)
            mert_ok += 1
            if idx % 25 == 0 or idx == len(audio_files):
                print(f"[mert330m] {idx}/{len(audio_files)} ({time.time()-t_m0:.1f}s elapsed)", flush=True)
        except Exception as exc:
            mert_err.append((fp.stem, str(exc)))
            print(f"[ERROR mert330m] {fp.stem}: {exc}", flush=True)

    print(f"MERT-v1-330M done in {time.time()-t_m0:.1f}s | ok={mert_ok}, cached={mert_cached}, errors={len(mert_err)}", flush=True)

    del mert_model, mert_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# 2) OpenMuQ/MuQ-large-msd-iter (1024-D)
from muq import MuQ

MUQ_ID = "OpenMuQ/MuQ-large-msd-iter"
MUQ_OUT = EMB_ROOT / "muq_large"
MUQ_SR = 24000
MUQ_BS = 4

t0 = time.time()
muq_model = MuQ.from_pretrained(MUQ_ID).to(DEVICE).eval()
# Patch EasyDict configs for transformers 5.x Wav2Vec2Conformer compatibility
patched = 0
for mod in muq_model.modules():
    cfg = getattr(mod, "config", None)
    if cfg is not None and not hasattr(cfg, "_attn_implementation"):
        try:
            cfg._attn_implementation = "eager"
            patched += 1
        except Exception:
            pass
print(f"Loaded {MUQ_ID} in {time.time()-t0:.1f}s (patched {patched} configs)", flush=True)


def muq_embed_batch(batch_wins):
    wav = torch.from_numpy(np.stack(batch_wins).astype(np.float32)).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda"), dtype=torch.float16):
        out = muq_model(wav, output_hidden_states=True)
        hs = getattr(out, "hidden_states", None)
        if hs is not None and len(hs) > 8:
            mid = hs[4:min(12, len(hs))]
            emb = torch.stack([h.float() for h in mid], dim=0).mean(dim=0).mean(dim=1)
            if torch.isfinite(emb).all():
                return emb.cpu().numpy()
        emb = out.last_hidden_state.float().mean(dim=1)
        return emb.cpu().numpy()


sample_a1 = decode_mono(audio_files[0], MUQ_SR)
sample_a2 = decode_mono(audio_files[1], MUQ_SR)
s_clip1 = sample_a1[len(sample_a1) // 3 : len(sample_a1) // 3 + 10 * MUQ_SR]
s_clip2 = sample_a2[len(sample_a2) // 3 : len(sample_a2) // 3 + 10 * MUQ_SR]
noise = np.random.RandomState(0).randn(10 * MUQ_SR).astype(np.float32) * 0.2
mq_emb = l2_norm(muq_embed_batch([s_clip1, s_clip2, noise]), axis=1)
cos_ss = float(mq_emb[0] @ mq_emb[1])
cos_sn = float(mq_emb[0] @ mq_emb[2])
print(f"[sanity:muq_large] dim={mq_emb.shape[1]}, cos(s1,s2)={cos_ss:.3f}, cos(s1,noise)={cos_sn:.3f}, gap={cos_ss-cos_sn:+.3f}", flush=True)
assert np.all(np.isfinite(mq_emb))
assert (cos_ss - cos_sn) > 0.02, f"MuQ-large separation too low: gap={cos_ss-cos_sn:+.3f}"

t_q0 = time.time()
muq_ok, muq_cached, muq_err = 0, 0, []
for idx, fp in enumerate(tqdm(audio_files, desc="MuQ-large"), 1):
    op = MUQ_OUT / f"{fp.stem}.npz"
    if op.exists():
        muq_cached += 1
        continue
    try:
        audio = decode_mono(fp, MUQ_SR)
        wins, starts = slice_nonoverlap(audio, MUQ_SR, win_s=10.0)
        chunks = [muq_embed_batch(wins[i : i + MUQ_BS]) for i in range(0, len(wins), MUQ_BS)]
        save_npz(op, np.concatenate(chunks, axis=0), starts, len(audio) / MUQ_SR, MUQ_ID)
        muq_ok += 1
        if idx % 25 == 0 or idx == len(audio_files):
            print(f"[muq_large] {idx}/{len(audio_files)} ({time.time()-t_q0:.1f}s elapsed)", flush=True)
    except Exception as exc:
        muq_err.append((fp.stem, str(exc)))
        print(f"[ERROR muq_large] {fp.stem}: {exc}", flush=True)

print(f"MuQ-large done in {time.time()-t_q0:.1f}s | ok={muq_ok}, cached={muq_cached}, errors={len(muq_err)}", flush=True)

del muq_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 3) Pack /content/embeddings.tar
mert_n = len(list(MERT_OUT.glob("*.npz")))
muq_n = len(list(MUQ_OUT.glob("*.npz")))
print(f"Saved npz counts: mert_v1_330m={mert_n}/{len(audio_files)}, muq_large={muq_n}/{len(audio_files)}", flush=True)

out_tar = Path("/content/embeddings.tar")
with tarfile.open(out_tar, "w") as tf:
    tf.add(MERT_OUT, arcname="mert_v1_330m")
    tf.add(MUQ_OUT, arcname="muq_large")
size_mb = out_tar.stat().st_size / (1024 * 1024)
print(f"Packed {out_tar} ({size_mb:.1f} MB)", flush=True)

if DRIVE_MODE:
    dest = Path("/content/drive/MyDrive/MappingMusicTaste/embeddings.tar")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_tar, dest)
    print(f"Copied to Drive: {dest}", flush=True)
