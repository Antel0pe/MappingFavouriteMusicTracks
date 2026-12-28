"""Ceiling benchmark, clustering, and calibrated strict S/A/B-bar Taste Oracle."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mapping_favourite_music_tracks.embeddings import (
    DEFAULT_EMBEDDINGS_DIR,
    encode_clap_texts,
)
from mapping_favourite_music_tracks.ingest import DEFAULT_DATA_DIR, DEFAULT_MANIFEST_PATH
from mapping_favourite_music_tracks.spotify_exports import (
    DEFAULT_META_PATH,
    all_credited_artists,
    normalize_primary_artist,
)

TIER_RANK = {"S": 5, "A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
OUT_DIR = Path("projects/embedding_oracle")

ZERO_SHOT_TAGS = [
    "bright upbeat female pop vocals",
    "catchy indie pop song with clear chorus",
    "energetic dance pop with driving four on the floor beat",
    "electropop with glossy synths and punchy drums",
    "soft acoustic indie folk guitar",
    "melancholic slow piano ballad",
    "breathy dreamy bedroom pop",
    "male indie rock vocals with electric guitar",
    "dark moody alternative pop with heavy bass",
    "rap hip hop vocals with trap beat",
    "chill lo-fi relaxed background music",
    "soaring emotional belted pop chorus",
    "whispered intimate soft singing",
    "funky groovy bassline pop",
    "nostalgic synthwave retro 80s pop",
    "country pop song with twangy guitar",
    "upbeat summery tropical house pop",
    "sad heartbreak midtempo pop song",
    "high energy anthemic festival chorus",
    "minimal sparse drums stripped back verse",
    "warm layered vocal harmonies stacked chorus",
    "edgy distorted punk rock guitars",
    "jazzy soulful smooth R&B vocals",
    "midtempo steady drum groove pop song",
    "high pitched airy female falsetto",
    "deep low male baritone vocals",
    "fast energetic rhythmic vocal delivery",
    "slow spacious ambient pop",
    "piano driven singer songwriter pop",
    "clean crisp modern pop production",
]


def _l2_norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(denom, eps)


def _load_manifest_map(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with manifest_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["spotify_id"]] = row
    return out


def _load_annotations(path: Path = DEFAULT_DATA_DIR / "annotations.json") -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")).get("tracks", {})


def _load_predictions(path: Path = DEFAULT_DATA_DIR / "predictions.json") -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")).get("tracks", {})


def _parse_pred_numeric(entry: dict | None) -> float:
    if not entry:
        return np.nan
    note = str(entry.get("note") or "")
    m = re.search(r"Mean6P80\s+([0-9.]+)", note)
    if m:
        return float(m.group(1))
    tier = str(entry.get("predicted_tier") or entry.get("tier") or "").upper()
    return float(TIER_RANK.get(tier, np.nan))


def _load_handcrafted_features(tid: str, features_dir: Path = DEFAULT_DATA_DIR / "features") -> np.ndarray | None:
    fp = features_dir / f"{tid}.json"
    if not fp.exists():
        return None
    d = json.loads(fp.read_text(encoding="utf-8"))
    sm = d.get("section_metrics") or {}
    wins = sm.get("windows") or []
    keys = ("beat_presence", "vocal_tone", "vocal_pitch_floor", "vocal_register_lift", "vocal_pace", "vocal_clarity")
    feats: list[float] = []
    if wins:
        voiced = [w for w in wins if w.get("is_voiced")]
        src = voiced if voiced else wins
        for k in keys:
            vals = np.array([float(w.get(k) or 0.0) for w in src], dtype=np.float32)
            feats.extend([
                float(np.mean(vals)),
                float(np.percentile(vals, 80)),
                float(np.percentile(vals, 90)),
                float(np.std(vals)),
            ])
        all6 = np.array([np.mean([float(w.get(k) or 0.0) for k in keys]) for w in src], dtype=np.float32)
        feats.extend([float(np.mean(all6)), float(np.percentile(all6, 80)), float(np.max(all6))])
        all4 = np.array([np.mean([float(w.get(k) or 0.0) for k in keys[:4]]) for w in src], dtype=np.float32)
        feats.extend([float(np.mean(all4)), float(np.percentile(all4, 80)), float(np.max(all4))])
    else:
        feats.extend([0.0] * (len(keys) * 4 + 6))

    beats = d.get("beats") or {}
    feats.append(float(beats.get("bpm") or 0.0))
    feats.append(float(beats.get("bpm_std") or 0.0))

    ip = d.get("instrumental_pitch") or {}
    ip_hz = [float(x) for x in (ip.get("hz") or []) if x is not None and np.isfinite(x)]
    feats.append(float(np.median(ip_hz)) if ip_hz else 0.0)

    ve = d.get("vocal_energy") or {}
    ve_db = [float(x) for x in (ve.get("window_db") or []) if x is not None and np.isfinite(x)]
    feats.append(float(np.percentile(ve_db, 80)) if ve_db else -30.0)
    feats.append(float(np.mean(ve_db)) if ve_db else -30.0)

    arr = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _load_emb(tid: str, model_dir: Path) -> dict[str, np.ndarray] | None:
    fp = model_dir / f"{tid}.npz"
    if not fp.exists():
        return None
    z = np.load(fp, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    if not np.all(np.isfinite(data["song_mean"])) or not np.all(np.isfinite(data["window_embeddings"])):
        raise RuntimeError(f"Non-finite values found in {fp}")
    return data


def _make_artist_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.zeros(len(y)), y, groups))
    for i, (tr, va) in enumerate(folds):
        tr_g = set(groups[tr])
        va_g = set(groups[va])
        assert len(tr_g & va_g) == 0, f"Artist leakage in fold {i}: {tr_g & va_g}"
    return folds


def _eval_scores(
    y_bin: np.ndarray,
    y_rank: np.ndarray,
    scores: np.ndarray,
    is_polo: np.ndarray,
    polo_sa: np.ndarray,
) -> dict[str, float]:
    valid = np.isfinite(scores)
    yb, yr, sc = y_bin[valid], y_rank[valid], scores[valid]
    roc = float(roc_auc_score(yb, sc))
    pr = float(average_precision_score(yb, sc))
    rho = float(spearmanr(yr, sc).statistic)
    # Balanced accuracy at median-ish or 0.5 probability / best-F1? Use 0.5 if prob in [0,1] else median
    if np.min(sc) >= 0.0 and np.max(sc) <= 1.0:
        bacc = float(balanced_accuracy_score(yb, (sc >= 0.5).astype(int)))
    else:
        bacc = float(balanced_accuracy_score(yb, (sc >= np.median(sc)).astype(int)))

    # Within-polo: S/A (1) vs B/C (0)
    pm = valid & is_polo
    polo_roc = float(roc_auc_score(polo_sa[pm], scores[pm])) if len(set(polo_sa[pm])) == 2 else float("nan")
    polo_rho = float(spearmanr(y_rank[pm], scores[pm]).statistic) if pm.sum() >= 5 else float("nan")
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "bacc": bacc,
        "spearman_rho": rho,
        "polo_roc_auc": polo_roc,
        "polo_spearman_rho": polo_rho,
    }


def _cv_logreg_oof(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    c_grid: tuple[float, ...] = (0.05, 0.2, 0.5, 1.0, 3.0, 10.0),
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OOF probabilities and decision logits using fixed/tuned L2 LogisticRegression."""
    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_logit = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        # Simple inner selection on train via heuristic small grid using fixed C=1.0 for tiny N=40 stability,
        # or inner CV when possible
        best_c = 1.0
        best_auc = -1.0
        inner_y = y[tr]
        if len(set(inner_y)) == 2 and len(tr) >= 16:
            inner_k = 3
            for c in c_grid:
                # Quick deterministic split without needing inner groups
                scores_in = np.zeros(len(tr))
                step = max(1, len(tr) // inner_k)
                ok = True
                for s in range(inner_k):
                    iv = np.arange(s * step, min(len(tr), (s + 1) * step) if s < inner_k - 1 else len(tr))
                    it = np.setdiff1d(np.arange(len(tr)), iv)
                    if len(set(inner_y[it])) < 2:
                        ok = False
                        break
                    steps = [("scaler", StandardScaler())] if scale else []
                    steps.append(("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)))
                    pipe = Pipeline(steps)
                    pipe.fit(X[tr][it], inner_y[it])
                    scores_in[iv] = pipe.decision_function(X[tr][iv])
                if ok:
                    auc = roc_auc_score(inner_y, scores_in)
                    if auc > best_auc:
                        best_auc = auc
                        best_c = c
        steps = [("scaler", StandardScaler())] if scale else []
        steps.append(("clf", LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000)))
        pipe = Pipeline(steps)
        pipe.fit(X[tr], y[tr])
        oof_p[va] = pipe.predict_proba(X[va])[:, 1]
        oof_logit[va] = pipe.decision_function(X[va])
    return oof_p, oof_logit


def _cv_pca_logreg_oof(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_components: int = 16,
    c: float = 0.5,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA(n_components) + L2 LogisticRegression strictly inside each fold."""
    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_logit = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        k = min(n_components, len(tr) - 1, X.shape[1])
        steps = [("scaler", StandardScaler())] if scale else []
        steps.append(("pca", PCA(n_components=k, random_state=42)))
        steps.append(("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)))
        pipe = Pipeline(steps)
        pipe.fit(X[tr], y[tr])
        oof_p[va] = pipe.predict_proba(X[va])[:, 1]
        oof_logit[va] = pipe.decision_function(X[va])
    return oof_p, oof_logit


def _cv_ridge_oof(
    X: np.ndarray,
    y_rank: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    alpha: float = 10.0,
    scale: bool = True,
) -> np.ndarray:
    oof = np.zeros(len(y_rank), dtype=np.float64)
    for tr, va in folds:
        steps = [("scaler", StandardScaler())] if scale else []
        steps.append(("reg", Ridge(alpha=alpha)))
        pipe = Pipeline(steps)
        pipe.fit(X[tr], y_rank[tr])
        oof[va] = pipe.predict(X[va])
    return oof


def _cv_centroid_oof(
    X_norm: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        pos_c = _l2_norm(X_norm[tr][y[tr] == 1].mean(axis=0))
        neg_c = _l2_norm(X_norm[tr][y[tr] == 0].mean(axis=0))
        direction = pos_c - neg_c
        oof[va] = X_norm[va] @ direction
    return oof


def _cv_mil_window_pool_oof(
    win_list: list[np.ndarray],
    song_mean: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    pool: str = "top3",
    c: float = 1.0,
) -> np.ndarray:
    """Fit L2 LogisticRegression on song_mean, score every 10s window of val song, aggregate via top-3 mean or p90."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
        clf.fit(song_mean[tr], y[tr])
        for idx in va:
            ws = clf.decision_function(win_list[idx])
            if pool == "top3":
                k = min(3, len(ws))
                oof[idx] = float(np.mean(np.sort(ws)[-k:]))
            elif pool == "p90":
                oof[idx] = float(np.percentile(ws, 90))
            else:
                oof[idx] = float(np.mean(ws))
    return oof


def _cv_mil_direct_window_oof(
    win_list: list[np.ndarray],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    pool: str = "top3",
    c: float = 0.5,
) -> np.ndarray:
    """Train directly on all labeled 10s windows (inherited song label), pool val windows via top-3 mean."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        Xw = np.concatenate([win_list[i] for i in tr], axis=0)
        yw = np.concatenate([np.full(len(win_list[i]), y[i], dtype=np.int32) for i in tr], axis=0)
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
        clf.fit(Xw, yw)
        for idx in va:
            ws = clf.decision_function(win_list[idx])
            if pool == "top3":
                k = min(3, len(ws))
                oof[idx] = float(np.mean(np.sort(ws)[-k:]))
            elif pool == "p90":
                oof[idx] = float(np.percentile(ws, 90))
            else:
                oof[idx] = float(np.mean(ws))
    return oof


def _format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = int(round(sec - m * 60))
    return f"{m}:{s:02d}"


def _top_clap_tags_for_vec(vec: np.ndarray, tag_embs: np.ndarray, tags: list[str], top_k: int = 5) -> list[tuple[str, float]]:
    vn = _l2_norm(vec)
    sims = tag_embs @ vn
    order = np.argsort(sims)[::-1][:top_k]
    return [(tags[i], round(float(sims[i]), 3)) for i in order]


def run_ceiling_benchmark(
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, object]:
    manifest = _load_manifest_map()
    anns = _load_annotations()
    preds = _load_predictions()

    clap_dir = embeddings_dir / "clap_music"
    mert_dir = embeddings_dir / "mert_v1_95m"
    has_mert = mert_dir.exists() and len(list(mert_dir.glob("*.npz"))) >= 40

    ids: list[str] = []
    rows_meta: list[dict[str, object]] = []
    clap_mean, clap_max, clap_std, clap_wins, clap_starts = [], [], [], [], []
    mert_mean, mert_max, mert_std, mert_wins = [], [], [], []
    hand_feats = []
    rule_scores = []

    for tid, a in sorted(anns.items()):
        tier = str(a.get("tier") or "").strip().upper()
        if not tier or tier not in TIER_RANK:
            continue
        ce = _load_emb(tid, clap_dir)
        hf = _load_handcrafted_features(tid)
        if ce is None or hf is None:
            continue
        me = _load_emb(tid, mert_dir) if has_mert else None
        if has_mert and me is None:
            continue

        row = manifest.get(tid, {})
        artist_str = str(row.get("artist_names") or a.get("artist_names") or "")
        track_name = str(row.get("track_name") or a.get("track_name") or tid)
        pls = str(row.get("playlists") or a.get("playlists") or "")

        ids.append(tid)
        rows_meta.append({
            "spotify_id": tid,
            "track_name": track_name,
            "artist_names": artist_str,
            "primary_artist": normalize_primary_artist(artist_str),
            "playlists": pls,
            "tier": tier,
            "rank": TIER_RANK[tier],
            "is_sab": 1 if tier in ("S", "A", "B") else 0,
            "is_polo": 1 if "polo" in pls else 0,
            "polo_sa": 1 if tier in ("S", "A") else 0,
            "rule_pred_tier": (preds.get(tid) or {}).get("predicted_tier", ""),
        })
        clap_mean.append(ce["song_mean"])
        clap_max.append(ce["song_max"])
        clap_std.append(ce["song_std"])
        clap_wins.append(ce["window_embeddings"])
        clap_starts.append(ce["window_starts_s"])
        if has_mert and me is not None:
            mert_mean.append(me["song_mean"])
            mert_max.append(me["song_max"])
            mert_std.append(me["song_std"])
            mert_wins.append(me["window_embeddings"])
        hand_feats.append(hf)
        rule_scores.append(_parse_pred_numeric(preds.get(tid)))

    X_cm = np.stack(clap_mean)
    X_cmax = np.stack(clap_max)
    X_cstd = np.stack(clap_std)
    X_hf = np.stack(hand_feats)
    rule_sc = np.asarray(rule_scores, dtype=np.float64)

    y_bin = np.array([m["is_sab"] for m in rows_meta], dtype=np.int32)
    y_rank = np.array([m["rank"] for m in rows_meta], dtype=np.float64)
    groups = np.array([m["primary_artist"] for m in rows_meta])
    is_polo = np.array([m["is_polo"] for m in rows_meta], dtype=bool)
    polo_sa = np.array([m["polo_sa"] for m in rows_meta], dtype=np.int32)

    folds = _make_artist_folds(y_bin, groups, n_splits=5)
    print(f"\n=== Ceiling Benchmark (N={len(ids)}, S/A/B={int(y_bin.sum())}, C/D={int((1-y_bin).sum())}, unique primary artists={len(set(groups))}) ===")
    print(f"5-fold StratifiedGroupKFold (zero primary-artist overlap verified)")
    for fi, (tr, va) in enumerate(folds):
        print(f"  Fold {fi}: train={len(tr)} (pos={y_bin[tr].sum()}), val={len(va)} (pos={y_bin[va].sum()}), artists_val={len(set(groups[va]))}")

    results_table: list[dict[str, object]] = []
    oof_store: dict[str, np.ndarray] = {}

    def record(name: str, sc: np.ndarray) -> None:
        oof_store[name] = sc
        m = _eval_scores(y_bin, y_rank, sc, is_polo, polo_sa)
        results_table.append({"model": name, **m})
        print(
            f"  {name:34s} | AUC={m['roc_auc']:.3f} | PR={m['pr_auc']:.3f} | "
            f"BalAcc={m['bacc']:.3f} | rho={m['spearman_rho']:+.3f} | "
            f"polo_AUC={m['polo_roc_auc']:.3f} | polo_rho={m['polo_spearman_rho']:+.3f}"
        )

    # 1. Existing rule-based predictions
    record("1. Rule-based Mean6P80", rule_sc)

    # 2. Hand-crafted 6-metric features
    p_hf, l_hf = _cv_logreg_oof(X_hf, y_bin, folds, scale=True)
    record("2a. 6-metric features (LogReg)", p_hf)
    r_hf = _cv_ridge_oof(X_hf, y_rank, folds, alpha=20.0, scale=True)
    record("2b. 6-metric features (Ridge)", r_hf)

    # 3. CLAP song-level
    sc_cent = _cv_centroid_oof(X_cm, y_bin, folds)
    record("3a. CLAP song_mean (Centroid)", sc_cent)
    p_cm, l_cm = _cv_logreg_oof(X_cm, y_bin, folds, scale=False, c_grid=(0.5, 1.0, 2.0, 5.0, 10.0, 25.0))
    record("3b. CLAP song_mean (LogReg)", p_cm)
    p_cm_pca, l_cm_pca = _cv_pca_logreg_oof(X_cm, y_bin, folds, n_components=16, c=0.5, scale=True)
    record("3c. CLAP song_mean (PCA16+LR)", p_cm_pca)
    r_cm = _cv_ridge_oof(X_cm, y_rank, folds, alpha=1.0, scale=False)
    record("3d. CLAP song_mean (Ridge)", r_cm)

    # 4. CLAP section-level
    X_c_mm = _l2_norm(np.concatenate([X_cm, X_cmax], axis=1))
    p_cmm, l_cmm = _cv_logreg_oof(X_c_mm, y_bin, folds, scale=False, c_grid=(0.5, 1.0, 2.0, 5.0, 10.0))
    record("4a. CLAP mean+max (LogReg)", p_cmm)
    sc_mil_t3 = _cv_mil_window_pool_oof(clap_wins, X_cm, y_bin, folds, pool="top3", c=5.0)
    record("4b. CLAP window top-3 (song clf)", sc_mil_t3)
    sc_mil_dir = _cv_mil_direct_window_oof(clap_wins, y_bin, folds, pool="top3", c=1.0)
    record("4c. CLAP window top-3 (MIL dir)", sc_mil_dir)

    # 5. MERT-v1-95M
    l_mm = None
    if has_mert:
        X_mm = np.stack(mert_mean)
        X_mmax = np.stack(mert_max)
        sc_mcent = _cv_centroid_oof(X_mm, y_bin, folds)
        record("5a. MERT-95M song_mean (Centroid)", sc_mcent)
        p_mm, l_mm = _cv_logreg_oof(X_mm, y_bin, folds, scale=True, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0, 3.0))
        record("5b. MERT-95M song_mean (LogReg)", p_mm)
        p_mm_pca, l_mm_pca = _cv_pca_logreg_oof(X_mm, y_bin, folds, n_components=16, c=0.5, scale=True)
        record("5c. MERT-95M song_mean (PCA16+LR)", p_mm_pca)
        r_mm = _cv_ridge_oof(X_mm, y_rank, folds, alpha=200.0, scale=True)
        record("5d. MERT-95M song_mean (Ridge)", r_mm)
        X_m_mm = np.concatenate([X_mm, X_mmax], axis=1)
        p_mmm, _ = _cv_logreg_oof(X_m_mm, y_bin, folds, scale=True, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0))
        record("5e. MERT-95M mean+max (LogReg)", p_mmm)
        sc_mmil = _cv_mil_direct_window_oof(mert_wins, y_bin, folds, pool="top3", c=0.05)
        record("5f. MERT-95M window top-3 (MIL)", sc_mmil)

    # 6. Combined models
    def znorm(v: np.ndarray) -> np.ndarray:
        return (v - np.mean(v)) / (np.std(v) + 1e-8)

    X_clap_hf = np.concatenate([X_cm, StandardScaler().fit_transform(X_hf) * 0.15], axis=1)
    # Better: strictly inside-fold standardization via late logit blend AND concat pipeline
    p_comb_ch, _ = _cv_logreg_oof(
        np.concatenate([StandardScaler().fit_transform(X_cm) * 0.05, StandardScaler().fit_transform(X_hf)], axis=1),
        y_bin, folds, scale=False, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0),
    )
    # Proper zero-leakage late fusion (equal z-scored OOF logits)
    l_ch_blend = 0.5 * znorm(l_cm) + 0.5 * znorm(l_hf)
    record("6a. Fusion: CLAP + 6-metric (50/50)", 1.0 / (1.0 + np.exp(-l_ch_blend)))

    if has_mert and l_mm is not None:
        l_cm_mert = 0.5 * znorm(l_cm) + 0.5 * znorm(l_mm)
        record("6b. Fusion: CLAP + MERT (50/50)", 1.0 / (1.0 + np.exp(-l_cm_mert)))
        l_all3 = (znorm(l_cm) + znorm(l_mm) + znorm(l_hf)) / 3.0
        record("6c. Fusion: CLAP+MERT+6met (eq)", 1.0 / (1.0 + np.exp(-l_all3)))

        # Joint PCA-free scaled concat inside pipeline
        X_joint = np.concatenate([X_cm, np.stack(mert_mean)], axis=1)
        p_joint, _ = _cv_logreg_oof(X_joint, y_bin, folds, scale=True, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0))
        record("6d. Concat: CLAP+MERT (LogReg)", p_joint)

    # 7. Additional Colab GPU foundation models (automatically run when present)
    extra_model_logits: dict[str, np.ndarray] = {}
    extra_model_mm_logits: dict[str, np.ndarray] = {}
    for label, subdir in (("MERT-330M", "mert_v1_330m"), ("MuQ-large", "muq_large")):
        mdir = embeddings_dir / subdir
        if not mdir.exists() or len(list(mdir.glob("*.npz"))) < len(ids):
            continue
        embs = [_load_emb(tid, mdir) for tid in ids]
        if any(e is None for e in embs):
            continue
        Xe_m = np.stack([e["song_mean"] for e in embs if e is not None])
        Xe_max = np.stack([e["song_max"] for e in embs if e is not None])
        Xe_wins = [e["window_embeddings"] for e in embs if e is not None]
        record(f"7. {label} song_mean (Centroid)", _cv_centroid_oof(Xe_m, y_bin, folds))
        p_em, l_em = _cv_logreg_oof(Xe_m, y_bin, folds, scale=True, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0, 3.0))
        record(f"7. {label} song_mean (LogReg)", p_em)
        extra_model_logits[label] = l_em
        p_ep, _ = _cv_pca_logreg_oof(Xe_m, y_bin, folds, n_components=16, c=0.5, scale=True)
        record(f"7. {label} song_mean (PCA16+LR)", p_ep)
        record(f"7. {label} song_mean (Ridge)", _cv_ridge_oof(Xe_m, y_rank, folds, alpha=200.0, scale=True))
        Xe_mm = np.concatenate([Xe_m, Xe_max], axis=1)
        p_emm, l_emm = _cv_logreg_oof(Xe_mm, y_bin, folds, scale=True, c_grid=(0.01, 0.05, 0.2, 0.5, 1.0, 3.0))
        record(f"7. {label} mean+max (LogReg)", p_emm)
        extra_model_mm_logits[label] = l_emm
        record(f"7. {label} win top-3 (song clf)", _cv_mil_window_pool_oof(Xe_wins, Xe_m, y_bin, folds, pool="top3", c=1.0))
        record(f"7. {label} win top-3 (MIL dir)", _cv_mil_direct_window_oof(Xe_wins, y_bin, folds, pool="top3", c=0.05))

    if "MERT-330M" in extra_model_logits and "MuQ-large" in extra_model_logits:
        l_3m = 0.5 * znorm(extra_model_logits["MERT-330M"]) + 0.5 * znorm(extra_model_logits["MuQ-large"])
        record("8a. Fusion: MERT330+MuQ (50/50)", 1.0 / (1.0 + np.exp(-l_3m)))
        l_3mmm = 0.5 * znorm(extra_model_mm_logits["MERT-330M"]) + 0.5 * znorm(extra_model_mm_logits["MuQ-large"])
        record("8b. Fusion: MERT330+MuQ m+max", 1.0 / (1.0 + np.exp(-l_3mmm)))
        l_all_emb = (znorm(l_cm) + znorm(extra_model_logits["MERT-330M"]) + znorm(extra_model_logits["MuQ-large"])) / 3.0
        record("8c. Fusion: CLAP+MERT330+MuQ", 1.0 / (1.0 + np.exp(-l_all_emb)))
        l_all_plus = (znorm(l_cm) + znorm(extra_model_mm_logits["MERT-330M"]) + znorm(extra_model_mm_logits["MuQ-large"]) + znorm(l_hf)) / 4.0
        record("8d. Fusion: All3(m+max)+6met", 1.0 / (1.0 + np.exp(-l_all_plus)))

    # Error analysis: where embedding (best of CLAP/CLAP+MERT) beats Rule-based Mean6P80
    best_sc = oof_store.get("6b. Fusion: CLAP + MERT (50/50)", oof_store["3b. CLAP song_mean (LogReg)"])
    rule_norm = (rule_sc - np.nanmin(rule_sc)) / (np.nanmax(rule_sc) - np.nanmin(rule_sc) + 1e-8)
    tag_embs = encode_clap_texts(ZERO_SHOT_TAGS)

    diffs = []
    for i, m in enumerate(rows_meta):
        emb_err = abs(m["is_sab"] - float(best_sc[i]))
        rule_err = abs(m["is_sab"] - float(rule_norm[i]))
        adv = rule_err - emb_err  # positive => embedding beat rule
        top_tags = [t for t, _ in _top_clap_tags_for_vec(X_cm[i], tag_embs, ZERO_SHOT_TAGS, top_k=4)]
        diffs.append({
            **m,
            "emb_prob": round(float(best_sc[i]), 3),
            "clap_prob": round(float(p_cm[i]), 3),
            "rule_score": round(float(rule_sc[i]), 1),
            "rule_norm": round(float(rule_norm[i]), 3),
            "emb_advantage": round(float(adv), 3),
            "clap_tags": top_tags,
        })

    emb_wins = sorted(diffs, key=lambda x: x["emb_advantage"], reverse=True)[:7]
    rule_wins = sorted(diffs, key=lambda x: x["emb_advantage"])[:5]

    # Also compute zero-shot tag separation: mean sim(S/A/B) - mean sim(C/D)
    tag_sims = X_cm @ tag_embs.T  # (N, P)
    tag_sep = []
    for j, tag in enumerate(ZERO_SHOT_TAGS):
        d_sim = float(tag_sims[y_bin == 1, j].mean() - tag_sims[y_bin == 0, j].mean())
        p_sim = float(tag_sims[is_polo & (polo_sa == 1), j].mean() - tag_sims[is_polo & (polo_sa == 0), j].mean())
        tag_sep.append({"tag": tag, "sab_minus_cd": round(d_sim, 4), "polo_sa_minus_bc": round(p_sim, 4)})
    tag_sep.sort(key=lambda x: x["sab_minus_cd"], reverse=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_graded": len(ids),
        "n_sab": int(y_bin.sum()),
        "n_cd": int((1 - y_bin).sum()),
        "n_unique_primary_artists": len(set(groups)),
        "has_mert": has_mert,
        "results": results_table,
        "embedding_wins": emb_wins,
        "rule_wins": rule_wins,
        "top_positive_tags": tag_sep[:8],
        "top_negative_tags": tag_sep[-8:][::-1],
        "per_track": diffs,
    }
    (out_dir / "ceiling_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nTop songs where Embedding Oracle BEAT 6-metric rule:")
    for d in emb_wins[:5]:
        print(f"  [{d['tier']} | rule={d['rule_pred_tier']} ({d['rule_score']})] emb={d['emb_prob']:.2f} | {d['artist_names']} - {d['track_name']} | tags: {', '.join(d['clap_tags'][:3])}")
    print("\nTop songs where 6-metric rule BEAT Embedding Oracle:")
    for d in rule_wins[:5]:
        print(f"  [{d['tier']} | rule={d['rule_pred_tier']} ({d['rule_score']})] emb={d['emb_prob']:.2f} | {d['artist_names']} - {d['track_name']} | tags: {', '.join(d['clap_tags'][:3])}")
    print("\nStrongest CLAP zero-shot tags (S/A/B - C/D):")
    for t in tag_sep[:5]:
        print(f"  +{t['sab_minus_cd']:.3f} (polo {t['polo_sa_minus_bc']:+.3f}) | {t['tag']}")
    print("Strongest negative CLAP zero-shot tags:")
    for t in tag_sep[-5:][::-1]:
        print(f"  {t['sab_minus_cd']:+.3f} (polo {t['polo_sa_minus_bc']:+.3f}) | {t['tag']}")

    return payload


def run_clustering(
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    meta_path: Path = DEFAULT_META_PATH,
    out_dir: Path = OUT_DIR,
) -> dict[str, object]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads(meta_path.read_text(encoding="utf-8"))["tracks"]
    clap_dir = embeddings_dir / "clap_music"
    mert_dir = embeddings_dir / "mert_v1_95m"

    items = []
    embs = []
    for tid, rec in sorted(meta.items()):
        ce = _load_emb(tid, clap_dir)
        if ce is None:
            continue
        items.append(rec)
        embs.append(ce["song_mean"])

    if len(items) < 20:
        raise RuntimeError(f"Too few embedded playlist tracks for clustering: {len(items)}")

    X = _l2_norm(np.stack(embs))
    eras = np.array([it["era"] for it in items])
    is_polo = np.array(["polo" in it["playlists"] for it in items], dtype=bool)
    dates = [it.get("latest_added_date") or "" for it in items]
    date_ord = np.array([
        (int(d[:4]) * 12 + int(d[5:7])) if len(d) >= 7 else 0
        for d in dates
    ])

    print(f"\n=== Playlist Clustering (N={len(items)} embedded 2023-2026 tracks, polo={int(is_polo.sum())}) ===")
    print("Era counts:", dict(Counter(eras)))

    sim = X @ X.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    best_k, best_sil, best_labels, best_method = 2, -1.0, None, ""
    k_summary = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        sil_km = float(silhouette_score(dist, km.labels_, metric="precomputed"))
        ari_km = float(adjusted_rand_score(eras, km.labels_))
        nmi_km = float(normalized_mutual_info_score(eras, km.labels_))

        agg = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit(dist)
        sil_ag = float(silhouette_score(dist, agg.labels_, metric="precomputed"))
        ari_ag = float(adjusted_rand_score(eras, agg.labels_))
        nmi_ag = float(normalized_mutual_info_score(eras, agg.labels_))

        k_summary.append({
            "k": k,
            "kmeans_sil": round(sil_km, 4),
            "kmeans_ari_era": round(ari_km, 4),
            "kmeans_nmi_era": round(nmi_km, 4),
            "agg_sil": round(sil_ag, 4),
            "agg_ari_era": round(ari_ag, 4),
            "agg_nmi_era": round(nmi_ag, 4),
        })
        print(
            f"  k={k} | KMeans sil={sil_km:.3f} ARI={ari_km:.3f} NMI={nmi_km:.3f} "
            f"| Agg sil={sil_ag:.3f} ARI={ari_ag:.3f} NMI={nmi_ag:.3f}"
        )
        # Prefer KMeans for balanced clusters when silhouette is close (Agg average often isolates 1-2 outliers)
        min_cluster = min(Counter(km.labels_).values())
        if min_cluster >= 5 and sil_km > best_sil:
            best_sil = sil_km
            best_k = k
            best_labels = km.labels_
            best_method = "kmeans"

    assert best_labels is not None
    tag_embs = encode_clap_texts(ZERO_SHOT_TAGS)

    clusters_info = []
    polo_counts = {}
    for c in sorted(set(int(x) for x in best_labels)):
        mask = best_labels == c
        centroid = _l2_norm(X[mask].mean(axis=0))
        sims_to_c = X[mask] @ centroid
        local_idxs = np.where(mask)[0]
        top_local = local_idxs[np.argsort(sims_to_c)[::-1][:5]]
        reps = [f"{items[i]['artist_names']} - {items[i]['track_name']} ({','.join(items[i]['playlists'])})" for i in top_local]
        c_dates = sorted([dates[i] for i in local_idxs if dates[i]])
        med_date = c_dates[len(c_dates) // 2] if c_dates else ""
        pl_counts = Counter(p for i in local_idxs for p in items[i]["playlists"])
        era_counts = Counter(eras[mask])
        tags = _top_clap_tags_for_vec(centroid, tag_embs, ZERO_SHOT_TAGS, top_k=5)
        n_polo = int(is_polo[mask].sum())
        polo_counts[c] = n_polo
        clusters_info.append({
            "cluster": c,
            "count": int(mask.sum()),
            "polo_count": n_polo,
            "polo_share": round(n_polo / max(1, int(is_polo.sum())), 3),
            "median_added_date": med_date,
            "era_counts": dict(era_counts),
            "playlist_counts": dict(pl_counts),
            "top_tags": [t for t, _ in tags],
            "representatives": reps,
        })
        print(f"\nCluster {c}: n={int(mask.sum())} | polo={n_polo}/{int(is_polo.sum())} | med_date={med_date} | eras={dict(era_counts)}")
        print(f"  Tags: {', '.join(t for t, _ in tags[:4])}")
        print(f"  Playlists: {dict(pl_counts)}")
        print(f"  Reps: {'; '.join(reps[:3])}")

    core_cluster = max(polo_counts, key=lambda c: polo_counts[c])
    ari_best = float(adjusted_rand_score(eras, best_labels))
    nmi_best = float(normalized_mutual_info_score(eras, best_labels))
    print(f"\nSelected {best_method} k={best_k} (sil={best_sil:.3f}, ARI_vs_era={ari_best:.3f}, NMI_vs_era={nmi_best:.3f})")
    print(f"Recent core cluster (most polo tracks): Cluster {core_cluster} ({polo_counts[core_cluster]}/{int(is_polo.sum())} polo tracks)")

    # Save 2D plot (PCA -> TSNE)
    pca_dim = min(20, X.shape[0] - 1, X.shape[1])
    Xp = PCA(n_components=pca_dim, random_state=42).fit_transform(X)
    perp = min(20, max(5, len(X) // 5))
    coords = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(Xp)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=150)
    era_colors = {"2025-2026": "#e11d48", "2024": "#2563eb", "2023": "#10b981", "other": "#94a3b8"}
    for era in ("2023", "2024", "2025-2026"):
        m = eras == era
        if m.any():
            axes[0].scatter(coords[m, 0], coords[m, 1], s=42, alpha=0.82, c=era_colors[era], label=f"{era} (n={int(m.sum())})", edgecolors="white", linewidths=0.4)
    axes[0].scatter(coords[is_polo, 0], coords[is_polo, 1], s=95, facecolors="none", edgecolors="black", linewidths=1.3, label="polo (outline)")
    axes[0].set_title(f"By Playlist Era (ARI={ari_best:.2f}, NMI={nmi_best:.2f})")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    cmap = plt.get_cmap("tab10")
    for c in sorted(set(int(x) for x in best_labels)):
        m = best_labels == c
        tag_short = clusters_info[c]["top_tags"][0].split()[:3]
        lbl = f"C{c} (n={int(m.sum())}, {' '.join(tag_short)})"
        if c == core_cluster:
            lbl += " [CORE]"
        axes[1].scatter(coords[m, 0], coords[m, 1], s=45, alpha=0.85, color=cmap(c), label=lbl, edgecolors="white", linewidths=0.4)
    axes[1].scatter(coords[is_polo, 0], coords[is_polo, 1], s=95, facecolors="none", edgecolors="black", linewidths=1.3, label="polo")
    axes[1].set_title(f"CLAP-music Sonic Clusters (KMeans k={best_k}, sil={best_sil:.2f})")
    axes[1].legend(fontsize=7.5, loc="best")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    fig.suptitle(f"Personal Spotify Playlists (2023–2026, N={len(items)} tracks)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "clusters.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    assignments = []
    for i, it in enumerate(items):
        assignments.append({
            "spotify_id": it["spotify_id"],
            "track_name": it["track_name"],
            "artist_names": it["artist_names"],
            "playlists": it["playlists"],
            "era": it["era"],
            "latest_added_date": it.get("latest_added_date", ""),
            "cluster": int(best_labels[i]),
            "is_core_cluster": int(best_labels[i]) == core_cluster,
            "is_polo": bool(is_polo[i]),
        })

    # Compute mean date-order correlation with pairwise cosine similarity (time-drift test)
    idx_i, idx_j = np.triu_indices(len(items), k=1)
    date_diff = np.abs(date_ord[idx_i] - date_ord[idx_j])
    pair_sim = sim[idx_i, idx_j]
    valid_d = (date_ord[idx_i] > 0) & (date_ord[idx_j] > 0)
    time_corr = float(spearmanr(date_diff[valid_d], pair_sim[valid_d]).statistic)
    print(f"Pairwise time-distance vs sonic-similarity Spearman rho = {time_corr:+.3f} (negative => closer in time = more similar)")

    payload = {
        "n_tracks": len(items),
        "n_polo": int(is_polo.sum()),
        "method": best_method,
        "best_k": best_k,
        "silhouette": round(best_sil, 4),
        "ari_vs_era": round(ari_best, 4),
        "nmi_vs_era": round(nmi_best, 4),
        "time_distance_sim_spearman": round(time_corr, 4),
        "k_summary": k_summary,
        "core_cluster": core_cluster,
        "clusters": clusters_info,
        "plot_path": str(plot_path),
        "assignments": assignments,
    }
    (out_dir / "cluster_assignments.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_blind_predictions_md(md_path: Path = Path("projects/indie_pop_blind_test/predictions.md")) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not md_path.exists():
        return out
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "---" in line or "Predicted Tier" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 6:
            track_col = re.sub(r"\*+", "", cols[1])
            pred_tier = re.sub(r"\*+", "", cols[4]).strip()
            payoff = cols[5].replace("`", "").strip()
            out[track_col.lower()] = {"pred_tier": pred_tier, "payoff": payoff, "label": track_col}
    return out


def _match_blind_md(artist: str, title: str, blind_map: dict[str, dict[str, str]]) -> dict[str, str]:
    key = f"{artist} — {title}".lower()
    if key in blind_map:
        return blind_map[key]
    tl = title.lower()
    al = normalize_primary_artist(artist)
    for k, v in blind_map.items():
        if tl in k and al in k:
            return v
    return {}


def _fit_platt(logits: np.ndarray, y: np.ndarray) -> LogisticRegression:
    cal = LogisticRegression(C=1e2, max_iter=1000)
    cal.fit(logits.reshape(-1, 1), y)
    return cal


def _knn5_pos_sim(cand_emb: np.ndarray, pos_embs: np.ndarray, cand_artist: str, pos_artists: np.ndarray) -> float:
    sims = pos_embs @ cand_emb
    mask = pos_artists != cand_artist
    valid = sims[mask] if mask.any() else sims
    k = min(5, len(valid))
    return float(np.mean(np.sort(valid)[-k:]))


def run_calibrated_oracle(
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    meta_path: Path = DEFAULT_META_PATH,
    out_dir: Path = OUT_DIR,
    *,
    precision_target: float = 0.85,
    oracle_model: str = "auto",
) -> dict[str, object]:
    manifest = _load_manifest_map()
    anns = _load_annotations()
    preds_json = _load_predictions()
    blind_md = _parse_blind_predictions_md()

    clap_dir = embeddings_dir / "clap_music"
    mert_dir = embeddings_dir / "mert_v1_95m"

    if oracle_model == "auto":
        clap_n = len(list(clap_dir.glob("*.npz"))) if clap_dir.exists() else 0
        mert_n = len(list(mert_dir.glob("*.npz"))) if mert_dir.exists() else 0
        has_mert = mert_n > 0 and mert_n >= clap_n
        use_clap = True
    elif oracle_model == "clap":
        has_mert = False
        use_clap = True
    elif oracle_model == "mert":
        has_mert = True
        use_clap = False
    elif oracle_model == "both":
        has_mert = True
        use_clap = True
    else:
        raise ValueError(f"Unknown oracle_model: {oracle_model}")

    def _feat_vec(ce: dict[str, np.ndarray] | None, me: dict[str, np.ndarray] | None) -> np.ndarray:
        if use_clap and has_mert:
            assert ce is not None and me is not None
            return _l2_norm(np.concatenate([ce["song_mean"], me["song_mean"]]))
        if has_mert:
            assert me is not None
            return me["song_mean"]
        assert ce is not None
        return ce["song_mean"]

    # Load cluster assignments if available
    cluster_fp = out_dir / "cluster_assignments.json"
    core_ids: set[str] = set()
    if cluster_fp.exists():
        cdata = json.loads(cluster_fp.read_text(encoding="utf-8"))
        for a in cdata["assignments"]:
            if a["is_core_cluster"] and a["era"] in ("2025-2026", "2024"):
                core_ids.add(a["spotify_id"])

    # Load graded set (50 tracks)
    g_ids, g_y, g_rank, g_groups, g_all_artists, g_is_polo, g_polo_sa = [], [], [], [], [], [], []
    g_clap, g_mert = [], []
    for tid, a in sorted(anns.items()):
        tier = str(a.get("tier") or "").strip().upper()
        if tier not in TIER_RANK:
            continue
        ce = _load_emb(tid, clap_dir)
        if ce is None:
            continue
        me = _load_emb(tid, mert_dir) if has_mert else None
        if has_mert and me is None:
            continue
        row = manifest.get(tid, {})
        artist_str = str(row.get("artist_names") or a.get("artist_names") or "")
        pls = str(row.get("playlists") or a.get("playlists") or "")
        g_ids.append(tid)
        g_y.append(1 if tier in ("S", "A", "B") else 0)
        g_rank.append(TIER_RANK[tier])
        g_groups.append(normalize_primary_artist(artist_str))
        g_all_artists.append(all_credited_artists(artist_str))
        g_is_polo.append("polo" in pls)
        g_polo_sa.append(1 if tier in ("S", "A") else 0)
        g_clap.append(ce["song_mean"])
        if has_mert and me is not None:
            g_mert.append(me["song_mean"])

    g_y = np.asarray(g_y, dtype=np.int32)
    g_rank = np.asarray(g_rank, dtype=np.float64)
    g_groups = np.asarray(g_groups)
    g_is_polo = np.asarray(g_is_polo, dtype=bool)
    g_polo_sa = np.asarray(g_polo_sa, dtype=np.int32)
    Xg_clap = _l2_norm(np.stack(g_clap))
    Xg_mert = _l2_norm(np.stack(g_mert)) if has_mert else None
    if use_clap and has_mert and Xg_mert is not None:
        Xg = _l2_norm(np.concatenate([Xg_clap, Xg_mert], axis=1))
        emb_name = "CLAP+MERT"
    elif has_mert and Xg_mert is not None:
        Xg = Xg_mert
        emb_name = "MERT-95M"
    else:
        Xg = Xg_clap
        emb_name = "CLAP"

    folds = _make_artist_folds(g_y, g_groups, n_splits=5)
    print(f"\n=== Calibrated S/A/B-Bar Oracle ({emb_name}, graded N={len(g_ids)}) ===")

    # Model 1: Pure graded (30 S/A/B vs 20 C/D)
    m1_p_raw, m1_logits = _cv_logreg_oof(Xg, g_y, folds, scale=has_mert, c_grid=(0.05, 0.2, 0.5, 1.0, 2.0, 5.0))
    m1_metrics = _eval_scores(g_y, g_rank, m1_p_raw, g_is_polo, g_polo_sa)
    print(f"Model 1 (Pure graded 30+/20-): AUC={m1_metrics['roc_auc']:.3f}, PR={m1_metrics['pr_auc']:.3f}, rho={m1_metrics['spearman_rho']:+.3f}, polo_AUC={m1_metrics['polo_roc_auc']:.3f}")

    # Load extra positives (recent 2024-2026 core cluster, not already graded) & extra passive negatives
    extra_pos_ids, extra_pos_X, extra_pos_g, extra_pos_all_a = [], [], [], []
    extra_neg_ids, extra_neg_X, extra_neg_g, extra_neg_all_a = [], [], [], []
    graded_set = set(g_ids)
    for tid, row in sorted(manifest.items()):
        if tid in graded_set:
            continue
        pls = str(row.get("playlists") or "")
        ce = _load_emb(tid, clap_dir)
        if ce is None:
            continue
        me = _load_emb(tid, mert_dir) if has_mert else None
        if has_mert and me is None:
            continue
        vec = _feat_vec(ce, me)
        artist_str = str(row.get("artist_names") or "")
        if tid in core_ids and "indie_pop" not in pls and "history_passive" not in pls:
            extra_pos_ids.append(tid)
            extra_pos_X.append(vec)
            extra_pos_g.append(normalize_primary_artist(artist_str))
            extra_pos_all_a.append(all_credited_artists(artist_str))
        elif "history_passive_2025_2026" in pls:
            extra_neg_ids.append(tid)
            extra_neg_X.append(vec)
            extra_neg_g.append(normalize_primary_artist(artist_str))
            extra_neg_all_a.append(all_credited_artists(artist_str))

    print(f"Extra training pool available: +{len(extra_pos_ids)} recent-cluster positives, +{len(extra_neg_ids)} passive autoplay negatives")

    # Model 2: Evaluate strictly on the 50 graded tracks with zero artist overlap!
    use_m2 = len(extra_pos_ids) >= 10
    m2_metrics = None
    m2_logits = None
    if use_m2:
        X_ep = np.stack(extra_pos_X)
        g_ep = np.asarray(extra_pos_g)
        X_en = np.stack(extra_neg_X) if extra_neg_X else np.zeros((0, Xg.shape[1]), dtype=np.float32)
        g_en = np.asarray(extra_neg_g) if extra_neg_g else np.array([], dtype=str)

        m2_logits = np.zeros(len(g_y), dtype=np.float64)
        m2_p_raw = np.zeros(len(g_y), dtype=np.float64)
        for tr, va in folds:
            va_artists = set(g_groups[va])
            # Strictly exclude any extra pos/neg sharing primary artist with val fold!
            ep_keep = np.array([a not in va_artists for a in g_ep], dtype=bool)
            X_parts = [Xg[tr]]
            y_parts = [g_y[tr]]
            if ep_keep.any():
                X_parts.append(X_ep[ep_keep])
                y_parts.append(np.ones(int(ep_keep.sum()), dtype=np.int32))
            if len(X_en) > 0:
                en_keep = np.array([a not in va_artists for a in g_en], dtype=bool)
                if en_keep.any():
                    X_parts.append(X_en[en_keep])
                    y_parts.append(np.zeros(int(en_keep.sum()), dtype=np.int32))
            X_tr_all = np.concatenate(X_parts, axis=0)
            y_tr_all = np.concatenate(y_parts, axis=0)
            steps = [("scaler", StandardScaler())] if has_mert else []
            steps.append(("clf", LogisticRegression(C=0.5 if has_mert else 2.0, class_weight="balanced", max_iter=2000)))
            pipe = Pipeline(steps)
            pipe.fit(X_tr_all, y_tr_all)
            m2_p_raw[va] = pipe.predict_proba(Xg[va])[:, 1]
            m2_logits[va] = pipe.decision_function(Xg[va])

        m2_metrics = _eval_scores(g_y, g_rank, m2_p_raw, g_is_polo, g_polo_sa)
        print(
            f"Model 2 (Expanded {len(extra_pos_ids)}+/+{len(extra_neg_ids)}-): "
            f"AUC={m2_metrics['roc_auc']:.3f}, PR={m2_metrics['pr_auc']:.3f}, "
            f"rho={m2_metrics['spearman_rho']:+.3f}, polo_AUC={m2_metrics['polo_roc_auc']:.3f}"
        )

    # Select winner by ROC-AUC on graded OOF (preferring Model 2 if within 0.01 or better for broader generalization)
    if use_m2 and m2_metrics is not None and m2_metrics["roc_auc"] >= m1_metrics["roc_auc"] - 0.015:
        chosen_name = "Model 2 (Expanded recent cluster + passive negatives)"
        chosen_logits = m2_logits
        chosen_metrics = m2_metrics
        X_train_full = [Xg]
        y_train_full = [g_y]
        if extra_pos_X:
            X_train_full.append(np.stack(extra_pos_X))
            y_train_full.append(np.ones(len(extra_pos_X), dtype=np.int32))
        if extra_neg_X:
            X_train_full.append(np.stack(extra_neg_X))
            y_train_full.append(np.zeros(len(extra_neg_X), dtype=np.int32))
        X_fit = np.concatenate(X_train_full, axis=0)
        y_fit = np.concatenate(y_train_full, axis=0)
        fit_c = 0.5 if has_mert else 2.0
    else:
        chosen_name = "Model 1 (Pure graded 30+/20-)"
        chosen_logits = m1_logits
        chosen_metrics = m1_metrics
        X_fit = Xg
        y_fit = g_y
        fit_c = 0.5 if has_mert else 2.0

    print(f"Chosen Oracle: {chosen_name}")

    # Fit Platt sigmoid calibration on chosen OOF logits
    platt = _fit_platt(chosen_logits, g_y)
    oof_p_cal = platt.predict_proba(chosen_logits.reshape(-1, 1))[:, 1]

    # Precision-Recall table on OOF graded tracks
    pr_rows = []
    tau_bar = None
    print("\nOOF Calibrated Precision-Recall Table (graded 50 tracks):")
    for tau in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        pred_pos = (oof_p_cal >= tau).astype(int)
        n_pred = int(pred_pos.sum())
        prec = float(precision_score(g_y, pred_pos, zero_division=0)) if n_pred > 0 else float("nan")
        rec = float(recall_score(g_y, pred_pos, zero_division=0))
        tp = int(((pred_pos == 1) & (g_y == 1)).sum())
        fp = int(((pred_pos == 1) & (g_y == 0)).sum())
        pr_rows.append({"tau": tau, "n_pred": n_pred, "tp": tp, "fp": fp, "precision": None if n_pred == 0 else round(prec, 3), "recall": round(rec, 3)})
        pstr = f"{prec:.3f}" if n_pred > 0 else "  -  "
        print(f"  tau={tau:.2f} | n_pred={n_pred:2d} (TP={tp:2d}, FP={fp:2d}) | prec={pstr} | rec={rec:.3f}")
        if tau_bar is None and n_pred >= 5 and prec >= precision_target:
            tau_bar = tau

    if tau_bar is None:
        # Strict fallback: pick highest tau with n_pred >= 3 and best precision
        cands = [r for r in pr_rows if r["n_pred"] >= 3 and r["precision"] is not None]
        if cands:
            cands.sort(key=lambda r: (r["precision"], r["recall"]), reverse=True)
            tau_bar = cands[0]["tau"]
        else:
            tau_bar = 0.80

    # OOD similarity floor on CLAP song_mean space (always available, clean geometry)
    pos_clap_embs = [Xg_clap[i] for i in range(len(g_y)) if g_y[i] == 1]
    pos_clap_artists = [g_groups[i] for i in range(len(g_y)) if g_y[i] == 1]
    if extra_pos_ids and "Model 2" in chosen_name:
        for tid in extra_pos_ids:
            ce = _load_emb(tid, clap_dir)
            if ce is not None:
                pos_clap_embs.append(ce["song_mean"])
                pos_clap_artists.append(normalize_primary_artist(manifest[tid]["artist_names"]))
    pos_clap_mat = _l2_norm(np.stack(pos_clap_embs))
    pos_clap_art = np.asarray(pos_clap_artists)

    loao_sims = np.array([
        _knn5_pos_sim(pos_clap_mat[i], pos_clap_mat, pos_clap_art[i], pos_clap_art)
        for i in range(len(pos_clap_mat))
    ])
    ood_floor = float(np.percentile(loao_sims, 10))
    print(f"\nStrict S/A/B bar: p_cal >= {tau_bar:.2f} AND CLAP knn5_pos_sim >= {ood_floor:.3f} (p10 of LOAO positives; median={float(np.median(loao_sims)):.3f})")

    # Fit final full oracle model
    steps = [("scaler", StandardScaler())] if has_mert else []
    steps.append(("clf", LogisticRegression(C=fit_c, class_weight="balanced", max_iter=2000)))
    final_pipe = Pipeline(steps)
    final_pipe.fit(X_fit, y_fit)

    # Also fit CLAP-only scorer for payoff 10s window attribution
    clap_win_clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000)
    clap_win_clf.fit(Xg_clap, g_y)

    train_artists_all = set()
    for a in g_all_artists:
        train_artists_all |= a
    if "Model 2" in chosen_name:
        for a in extra_pos_all_a:
            train_artists_all |= a
        for a in extra_neg_all_a:
            train_artists_all |= a

    def score_pool(target_ids: list[str], pool_label: str) -> list[dict[str, object]]:
        scored = []
        for tid in target_ids:
            ce = _load_emb(tid, clap_dir)
            if ce is None:
                continue
            me = _load_emb(tid, mert_dir) if has_mert else None
            if has_mert and me is None:
                continue
            vec = _feat_vec(ce, me)
            logit = float(final_pipe.decision_function(vec.reshape(1, -1))[0])
            p_cal = float(platt.predict_proba(np.array([[logit]]))[0, 1])

            row = manifest.get(tid, {})
            artist = str(row.get("artist_names") or "")
            title = str(row.get("track_name") or "")
            pa = normalize_primary_artist(artist)
            art_overlap = sorted(all_credited_artists(artist) & train_artists_all)
            knn5 = _knn5_pos_sim(ce["song_mean"], pos_clap_mat, pa, pos_clap_art)
            hits_bar = bool((p_cal >= tau_bar) and (knn5 >= ood_floor))

            # Payoff 10s window via CLAP direction
            ws = clap_win_clf.decision_function(ce["window_embeddings"])
            best_wi = int(np.argmax(ws))
            t0 = float(ce["window_starts_s"][best_wi])
            payoff_ts = f"{_format_mmss(t0)}–{_format_mmss(t0 + 10.0)}"

            bm = _match_blind_md(artist, title, blind_md)
            pj = preds_json.get(tid) or {}

            scored.append({
                "spotify_id": tid,
                "artist_names": artist,
                "track_name": title,
                "p_cal": round(p_cal, 3),
                "logit": round(logit, 3),
                "knn5_sim": round(knn5, 3),
                "hits_bar": hits_bar,
                "payoff_10s": payoff_ts,
                "artist_in_train": bool(art_overlap),
                "overlap_artists": art_overlap,
                "rule_pred_tier": pj.get("predicted_tier", ""),
                "rule_mean6p80": _parse_pred_numeric(pj) if pj else None,
                "blind_md_tier": bm.get("pred_tier", ""),
                "blind_md_payoff": bm.get("payoff", ""),
            })
        scored.sort(key=lambda x: x["p_cal"], reverse=True)
        n_hits = sum(1 for x in scored if x["hits_bar"])
        print(f"\n=== {pool_label}: {n_hits} / {len(scored)} HIT THE S/A/B BAR (tau>={tau_bar:.2f}, knn5>={ood_floor:.3f}) ===")
        if n_hits == 0:
            print("  >>> NONE HIT THE BAR <<<")
        else:
            for r in [x for x in scored if x["hits_bar"]]:
                ov = f" [ARTIST OVERLAP: {','.join(r['overlap_artists'])}]" if r["artist_in_train"] else ""
                print(f"  [HIT] p={r['p_cal']:.3f} sim={r['knn5_sim']:.3f} | rule={r['rule_pred_tier'] or '?'} blind={r['blind_md_tier'] or '?'} | payoff={r['payoff_10s']} | {r['artist_names']} - {r['track_name']}{ov}")
        print("  Top 8 diagnostic scores (items not marked [HIT] are BELOW BAR):")
        for r in scored[:8]:
            status = "HIT  " if r["hits_bar"] else "below"
            print(f"    [{status}] p={r['p_cal']:.3f} sim={r['knn5_sim']:.3f} | rule={r['rule_pred_tier'] or '?'} blind={r['blind_md_tier'] or '?'} | {r['payoff_10s']} | {r['artist_names']} - {r['track_name']}")
        return scored

    # Pool 1: 31 ungraded indie_pop_mix tracks
    ungraded_ids = [
        tid for tid, row in sorted(manifest.items())
        if "indie_pop_mix" in str(row.get("playlists") or "") and tid not in graded_set
    ]
    pool1 = score_pool(ungraded_ids, "Unseen Pool #1 (Ungraded indie_pop_mix)")

    # Pool 2: Fresh indie_pop_unseen tracks (if downloaded & embedded)
    unseen_ids = [
        tid for tid, row in sorted(manifest.items())
        if "indie_pop_unseen" in str(row.get("playlists") or "") and tid not in graded_set
    ]
    pool2 = score_pool(unseen_ids, "Unseen Pool #2 (Fresh indie_pop_unseen)") if unseen_ids else []

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedding_model": emb_name,
        "chosen_oracle": chosen_name,
        "model1_metrics": m1_metrics,
        "model2_metrics": m2_metrics,
        "extra_pos_count": len(extra_pos_ids),
        "extra_neg_count": len(extra_neg_ids),
        "precision_target": precision_target,
        "tau_bar": tau_bar,
        "ood_floor": round(ood_floor, 4),
        "loao_pos_sim_median": round(float(np.median(loao_sims)), 4),
        "pr_table": pr_rows,
        "pool1_ungraded_indie_pop_mix": {
            "total": len(pool1),
            "hits_count": sum(1 for x in pool1 if x["hits_bar"]),
            "tracks": pool1,
        },
        "pool2_fresh_indie_pop_unseen": {
            "total": len(pool2),
            "hits_count": sum(1 for x in pool2 if x["hits_bar"]),
            "tracks": pool2,
        },
    }
    (out_dir / "oracle_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Taste Oracle: ceiling benchmark, clustering, and calibrated scoring.")
    parser.add_argument("--mode", choices=("ceiling", "cluster", "oracle", "all"), default="all")
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--precision-target", type=float, default=0.85)
    parser.add_argument("--oracle-model", choices=("auto", "clap", "mert", "both"), default="auto")
    args = parser.parse_args(argv)

    if args.mode in ("ceiling", "all"):
        run_ceiling_benchmark(args.embeddings_dir, args.out_dir)
    if args.mode in ("cluster", "all"):
        run_clustering(args.embeddings_dir, DEFAULT_META_PATH, args.out_dir)
    if args.mode in ("oracle", "all"):
        run_calibrated_oracle(args.embeddings_dir, DEFAULT_META_PATH, args.out_dir, precision_target=args.precision_target, oracle_model=args.oracle_model)


if __name__ == "__main__":
    main()
