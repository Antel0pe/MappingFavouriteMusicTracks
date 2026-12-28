"""Extract pretrained music audio embeddings (CLAP-music and optional MERT-v1-95M)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from mapping_favourite_music_tracks.audio_analysis import _decode_audio_mono
from mapping_favourite_music_tracks.ingest import DEFAULT_AUDIO_DIR, DEFAULT_DATA_DIR

DEFAULT_EMBEDDINGS_DIR = DEFAULT_DATA_DIR / "embeddings"
CLAP_MODEL_ID = "laion/larger_clap_music_and_speech"
CLAP_SR = 48000
CLAP_WINDOW_S = 10.0
CLAP_MIN_TAIL_S = 3.0

MERT_MODEL_ID = "m-a-p/MERT-v1-95M"
MERT_SR = 24000
MERT_WINDOW_S = 5.0
MERT_NUM_WINDOWS = 6

AUDIO_EXTS = (".opus", ".m4a", ".mp3", ".wav", ".ogg", ".flac", ".webm")

_CLAP_CACHE: dict[str, tuple[object, object]] = {}
_MERT_CACHE: dict[str, tuple[object, object]] = {}


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(denom, eps)


def _extract_tensor(out: object) -> object:
    """Handle transformers 4.x tensor returns and 5.x model output objects."""
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "audio_embeds", "text_embeds", "last_hidden_state"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported embedding output type: {type(out)!r}")


def _get_clap(model_id: str = CLAP_MODEL_ID):
    if model_id not in _CLAP_CACHE:
        import torch
        from transformers import ClapModel, ClapProcessor

        torch.set_num_threads(4)
        processor = ClapProcessor.from_pretrained(model_id)
        model = ClapModel.from_pretrained(model_id)
        model.eval()
        _CLAP_CACHE[model_id] = (processor, model)
    return _CLAP_CACHE[model_id]


def _get_mert(model_id: str = MERT_MODEL_ID):
    if model_id not in _MERT_CACHE:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        torch.set_num_threads(4)
        processor = Wav2Vec2FeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        model.config.output_hidden_states = True
        model.eval()
        _MERT_CACHE[model_id] = (processor, model)
    return _MERT_CACHE[model_id]


def _slice_nonoverlap_windows(
    audio: np.ndarray,
    sr: int,
    window_s: float = CLAP_WINDOW_S,
    min_tail_s: float = CLAP_MIN_TAIL_S,
) -> tuple[list[np.ndarray], np.ndarray]:
    win_len = int(round(window_s * sr))
    min_tail = int(round(min_tail_s * sr))
    total = len(audio)
    if total == 0:
        raise ValueError("Empty audio array")

    windows: list[np.ndarray] = []
    starts: list[float] = []

    if total < win_len:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:total] = audio
        windows.append(padded)
        starts.append(0.0)
        return windows, np.asarray(starts, dtype=np.float32)

    pos = 0
    while pos + win_len <= total:
        windows.append(audio[pos : pos + win_len].astype(np.float32, copy=False))
        starts.append(pos / sr)
        pos += win_len

    rem = total - pos
    if rem >= min_tail:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:rem] = audio[pos:]
        windows.append(padded)
        starts.append(pos / sr)

    return windows, np.asarray(starts, dtype=np.float32)


def _slice_even_windows(
    audio: np.ndarray,
    sr: int,
    window_s: float = MERT_WINDOW_S,
    num_windows: int = MERT_NUM_WINDOWS,
    start_frac: float = 0.15,
    end_frac: float = 0.85,
) -> tuple[list[np.ndarray], np.ndarray]:
    win_len = int(round(window_s * sr))
    total = len(audio)
    if total <= win_len:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:total] = audio
        return [padded], np.asarray([0.0], dtype=np.float32)

    lo = int(round(total * start_frac))
    hi = int(round(total * end_frac)) - win_len
    if hi <= lo:
        lo = 0
        hi = total - win_len

    centers = np.linspace(lo, hi, num_windows)
    windows: list[np.ndarray] = []
    starts: list[float] = []
    for c in centers:
        pos = max(0, min(total - win_len, int(round(c))))
        windows.append(audio[pos : pos + win_len].astype(np.float32, copy=False))
        starts.append(pos / sr)
    return windows, np.asarray(starts, dtype=np.float32)


def _save_npz(
    out_path: Path,
    window_embeddings: np.ndarray,
    window_starts_s: np.ndarray,
    duration_s: float,
    model_id: str,
) -> dict[str, np.ndarray]:
    win_emb = _l2_normalize(window_embeddings, axis=1).astype(np.float32)
    if not np.all(np.isfinite(win_emb)):
        raise RuntimeError(f"Non-finite embeddings produced for {out_path}")

    song_mean = _l2_normalize(win_emb.mean(axis=0, keepdims=False), axis=0).astype(np.float32)
    song_max = win_emb.max(axis=0).astype(np.float32)
    song_std = win_emb.std(axis=0).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    payload = {
        "window_embeddings": win_emb,
        "window_starts_s": np.asarray(window_starts_s, dtype=np.float32),
        "song_mean": song_mean,
        "song_max": song_max,
        "song_std": song_std,
        "duration_s": np.asarray(duration_s, dtype=np.float32),
        "model_id": np.asarray(model_id),
    }
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(out_path)
    return payload


def extract_clap_track(
    audio_path: Path,
    out_path: Path,
    *,
    batch_size: int = 8,
    overwrite: bool = False,
    model_id: str = CLAP_MODEL_ID,
) -> tuple[dict[str, np.ndarray], float]:
    if out_path.exists() and not overwrite:
        data = dict(np.load(out_path, allow_pickle=False))
        return data, 0.0

    import torch

    t0 = time.perf_counter()
    processor, model = _get_clap(model_id)
    audio = _decode_audio_mono(audio_path, sample_rate=CLAP_SR)
    duration_s = float(len(audio) / CLAP_SR)
    windows, starts_s = _slice_nonoverlap_windows(audio, CLAP_SR, CLAP_WINDOW_S, CLAP_MIN_TAIL_S)

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            try:
                inputs = processor(audio=batch, sampling_rate=CLAP_SR, return_tensors="pt")
            except TypeError:
                inputs = processor(audios=batch, sampling_rate=CLAP_SR, return_tensors="pt")
            feats = _extract_tensor(model.get_audio_features(**inputs))
            if feats.ndim != 2 or feats.shape[1] != 512:
                raise RuntimeError(f"Unexpected CLAP audio feature shape: {tuple(feats.shape)}")
            chunks.append(feats.detach().cpu().numpy().astype(np.float32))

    win_emb = np.concatenate(chunks, axis=0)
    payload = _save_npz(out_path, win_emb, starts_s, duration_s, model_id)
    return payload, time.perf_counter() - t0


def encode_clap_texts(prompts: list[str], model_id: str = CLAP_MODEL_ID) -> np.ndarray:
    """Encode text prompts into L2-normalized CLAP embeddings (P, 512)."""
    import torch

    processor, model = _get_clap(model_id)
    with torch.no_grad():
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        feats = _extract_tensor(model.get_text_features(**inputs))
    arr = feats.detach().cpu().numpy().astype(np.float32)
    return _l2_normalize(arr, axis=1)


def run_clap_sanity_check(audio_path: Path, model_id: str = CLAP_MODEL_ID) -> None:
    """Verify CLAP checkpoint is uncollapsed and audio/text projections are aligned."""
    import torch

    processor, model = _get_clap(model_id)
    audio = _decode_audio_mono(audio_path, sample_rate=CLAP_SR)
    start = min(len(audio) // 3, max(0, len(audio) - 10 * CLAP_SR))
    clip = audio[start : start + 10 * CLAP_SR]
    noise = np.random.RandomState(0).randn(10 * CLAP_SR).astype(np.float32) * 0.2
    texts = ["bright upbeat female pop vocals", "heavy metal distorted electric guitar", "static white noise"]

    with torch.no_grad():
        inp = processor(audio=[clip, noise], text=texts, sampling_rate=CLAP_SR, return_tensors="pt", padding=True)
        out = model(**inp)
        ae = out.audio_embeds.detach().cpu().numpy()
        te = out.text_embeds.detach().cpu().numpy()
        af = _extract_tensor(model.get_audio_features(input_features=inp["input_features"])).detach().cpu().numpy()
        af_n = _l2_normalize(af, axis=1)
        tf = _extract_tensor(model.get_text_features(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])).detach().cpu().numpy()
        tf_n = _l2_normalize(tf, axis=1)

    cos_song_noise = float(ae[0] @ ae[1])
    cos_song_pop = float(ae[0] @ te[0])
    cos_noise_txt = float(ae[1] @ te[2])
    cos_proj_match_a = float(ae[0] @ af_n[0])
    cos_proj_match_t = float(te[0] @ tf_n[0])
    print(
        f"[sanity:clap] {model_id} | cos(song,noise)={cos_song_noise:.3f}, "
        f"cos(song,pop)={cos_song_pop:.3f}, cos(noise,static)={cos_noise_txt:.3f}, "
        f"match_a={cos_proj_match_a:.4f}, match_t={cos_proj_match_t:.4f}"
    )
    if cos_song_noise >= 0.45:
        raise RuntimeError(f"CLAP sanity failed: cos(song, noise)={cos_song_noise:.3f} >= 0.45")
    if cos_song_pop <= 0.30:
        raise RuntimeError(f"CLAP sanity failed: cos(song, pop)={cos_song_pop:.3f} <= 0.30")
    if cos_proj_match_a < 0.999 or cos_proj_match_t < 0.999:
        raise RuntimeError(f"CLAP feature API mismatch: match_a={cos_proj_match_a:.4f}, match_t={cos_proj_match_t:.4f}")


def extract_mert_track(
    audio_path: Path,
    out_path: Path,
    *,
    batch_size: int = 3,
    overwrite: bool = False,
    model_id: str = MERT_MODEL_ID,
    num_windows: int = MERT_NUM_WINDOWS,
    window_s: float = MERT_WINDOW_S,
) -> tuple[dict[str, np.ndarray], float]:
    if out_path.exists() and not overwrite:
        data = dict(np.load(out_path, allow_pickle=False))
        return data, 0.0

    import torch

    t0 = time.perf_counter()
    processor, model = _get_mert(model_id)
    audio = _decode_audio_mono(audio_path, sample_rate=MERT_SR)
    duration_s = float(len(audio) / MERT_SR)
    windows, starts_s = _slice_even_windows(audio, MERT_SR, window_s=window_s, num_windows=num_windows)

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            inputs = processor(batch, sampling_rate=MERT_SR, return_tensors="pt", padding=True)
            layer_outs: list[torch.Tensor] = []
            hooks = [
                lyr.register_forward_hook(
                    lambda _m, _i, o: layer_outs.append((o[0] if isinstance(o, tuple) else o).detach())
                )
                for lyr in model.encoder.layers
            ]
            try:
                _ = model(**inputs)
            finally:
                for h in hooks:
                    h.remove()
            if len(layer_outs) < 10:
                raise RuntimeError(f"Expected >=10 hooked MERT encoder layers, got {len(layer_outs)}")
            # Average mid-to-high musical layers 3..9 (indices 3:10) across layers and time frames
            hs = torch.stack(layer_outs[3:10], dim=0)  # (7, B, T, D)
            emb = hs.mean(dim=0).mean(dim=1)  # (B, D)
            chunks.append(emb.cpu().numpy().astype(np.float32))

    win_emb = np.concatenate(chunks, axis=0)
    payload = _save_npz(out_path, win_emb, starts_s, duration_s, model_id)
    return payload, time.perf_counter() - t0


def list_audio_files(audio_dir: Path = DEFAULT_AUDIO_DIR, track_ids: Iterable[str] | None = None) -> list[tuple[str, Path]]:
    wanted = set(track_ids) if track_ids is not None else None
    found: dict[str, Path] = {}
    for ext in AUDIO_EXTS:
        for fp in sorted(audio_dir.glob(f"*{ext}")):
            tid = fp.stem
            if wanted is not None and tid not in wanted:
                continue
            found.setdefault(tid, fp)
    return sorted(found.items(), key=lambda kv: kv[0])


def run_extraction(
    model_key: str,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    *,
    track_ids: list[str] | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    batch_size: int | None = None,
) -> dict[str, object]:
    items = list_audio_files(audio_dir, track_ids)
    if limit is not None:
        items = items[:limit]

    if model_key == "clap":
        sub = embeddings_dir / "clap_music"
        bs = batch_size or 8
        fn = lambda ap, op: extract_clap_track(ap, op, batch_size=bs, overwrite=overwrite)
        # Warm load before timing tracks
        t_load0 = time.perf_counter()
        _get_clap()
        load_s = time.perf_counter() - t_load0
    elif model_key == "mert":
        sub = embeddings_dir / "mert_v1_95m"
        bs = batch_size or 3
        fn = lambda ap, op: extract_mert_track(ap, op, batch_size=bs, overwrite=overwrite)
        t_load0 = time.perf_counter()
        _get_mert()
        load_s = time.perf_counter() - t_load0
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    sub.mkdir(parents=True, exist_ok=True)
    times: list[float] = []
    skipped = 0
    errors: list[tuple[str, str]] = []
    dim = None

    print(f"[{model_key}] loaded in {load_s:.1f}s | processing {len(items)} tracks -> {sub}")
    for idx, (tid, ap) in enumerate(items, 1):
        op = sub / f"{tid}.npz"
        try:
            payload, dt = fn(ap, op)
            dim = int(payload["song_mean"].shape[0])
            if dt == 0.0:
                skipped += 1
            else:
                times.append(dt)
                print(f"  [{model_key}] {idx}/{len(items)} {tid}: {dt:.2f}s (W={payload['window_embeddings'].shape[0]}, D={dim})", flush=True)
        except Exception as exc:
            errors.append((tid, str(exc)))
            print(f"  [{model_key}] {idx}/{len(items)} {tid}: ERROR {exc}", flush=True)

    mean_s = float(np.mean(times)) if times else 0.0
    total_s = float(np.sum(times))
    print(
        f"[{model_key}] done: processed={len(times)}, cached={skipped}, errors={len(errors)}, "
        f"mean={mean_s:.2f}s/track, total={total_s:.1f}s, projected_250={mean_s * 250 / 60:.1f}m"
    )
    return {
        "model": model_key,
        "load_s": load_s,
        "processed": len(times),
        "cached": skipped,
        "errors": errors,
        "mean_s": mean_s,
        "total_s": total_s,
        "dim": dim,
        "projected_250_min": mean_s * 250 / 60.0,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="extract-embeddings", description="Extract CLAP-music / MERT audio embeddings.")
    parser.add_argument("--model", choices=("clap", "mert", "both"), default="clap")
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    args = parser.parse_args(argv)

    if args.sanity_check:
        sample = DEFAULT_AUDIO_DIR / "7IQunvJ0eBWTKpbmIQxq7v.opus"
        if not sample.exists():
            items = list_audio_files(args.audio_dir)
            sample = items[0][1]
        run_clap_sanity_check(sample)
        return

    models = ("clap", "mert") if args.model == "both" else (args.model,)
    for mk in models:
        run_extraction(
            mk,
            audio_dir=args.audio_dir,
            embeddings_dir=args.embeddings_dir,
            track_ids=args.ids,
            limit=args.limit,
            overwrite=args.overwrite,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
