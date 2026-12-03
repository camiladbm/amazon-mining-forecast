"""
Step 5. Evaluate the models.   python src/evaluate.py            (~10 min)

All parts use feature years t = 2020..2024 (new mining in t+1 = 2021..2025).

1. Ring statistics: for never-mined cells, the share of new mining within 10 km of existing mining,
   the median distance, and the share of never-mined cell-years the ring covers.
2. Rolling evaluation: train on years < t, test on t. Models are trained on the whole basin ("pooled") and,
   for comparison, on each country alone ("country-only"). PR-AUC (mean over test years) for all cells and
   never-mined cells, by country, against two simple rules: distance to the nearest mining, and last year's
   new mining (in the cell, then within 10 km, then distance).
3. Inside the 10 km ring: ring-trained models against the same two rules, with the paired gain over last
   year's new mining.

Uncertainty
  - Block bootstrap: 50 km x 50 km blocks of cells are resampled together (all years of each cell), because
    neighbouring cells are strongly correlated. Each draw re-weights blocks by how often they are drawn instead
    of copying rows, which gives the same estimate faster.
  - Spread across test years: the lowest and highest yearly PR-AUC (only five test years).

Outputs: results/ring_stats.csv, results/rolling_results.csv, results/ring_results.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import models as M
from config import BLOCK_KM, PANEL_V3, RING_KM, TEST_YEARS

MIN_POS = 10  # report intervals only when a subset has at least this many positives


def year_aps(d, m):
    """PR-AUC of each test year (years with at least one positive)."""
    return [average_precision_score(g.label, g[m]) for _, g in d.groupby("year") if g.label.sum() > 0]


def mean_ap(d, m, w=None):
    """PR-AUC averaged over test years; w = optional per-row bootstrap weights."""
    out = []
    for _, ix in d.groupby("year").indices.items():
        y = d.label.values[ix]
        ww = None if w is None else w[ix]
        if (y * (1 if ww is None else ww)).sum() > 0:
            out.append(average_precision_score(y, d[m].values[ix], sample_weight=ww))
    return np.mean(out) if out else np.nan


def boot_weights(d, n_boot, rng):
    """Yield per-row weights for a block bootstrap (blocks of neighbouring cells, all years together)."""
    codes, uniq = pd.factorize(d.block_id)
    for _ in range(n_boot):
        draws = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
        yield draws[codes].astype(float)


def ring_stats(P):
    rows = []
    T = P[P.year.isin(TEST_YEARS) & (P.frontier == 1)]
    for country, g in [("all", T)] + list(T.groupby("country")):
        pos = g[g.label == 1]
        rows.append({"country": country, "never-mined positives": len(pos),
                     "within ring": int((pos.dist_nearest_mining_km <= RING_KM).sum()),
                     "share within ring": (pos.dist_nearest_mining_km <= RING_KM).mean() if len(pos) else np.nan,
                     "median distance km": pos.dist_nearest_mining_km.median(),
                     "ring share of never-mined cell-years": (g.dist_nearest_mining_km <= RING_KM).mean()})
    return pd.DataFrame(rows)


def fit_predict(tr, te, name):
    te[f"Logistic past mining ({name})"] = (M.logit().fit(M.prep(tr, M.PAST_MINING), tr.label)
                                           .predict_proba(M.prep(te, M.PAST_MINING))[:, 1])
    te[f"Logistic all ({name})"] = (M.logit().fit(M.prep(tr, M.FEATS), tr.label)
                                   .predict_proba(M.prep(te, M.FEATS))[:, 1])
    te[f"XGBoost all ({name})"] = (M.mono_xgb(M.FEATS, tr.label).fit(tr[M.FEATS], tr.label)
                                   .predict_proba(te[M.FEATS])[:, 1])
    return te


def rolling(P, countries, n_boot, rng):
    parts = []
    for t in TEST_YEARS:
        tr, te = P[P.year < t], P[P.year == t].copy()
        te["Baseline: distance"] = -te.dist_nearest_mining_km
        te["Baseline: last year's new mining"] = M.last_year_score(te)
        te = fit_predict(tr, te, "pooled")
        local = []
        for c in countries:  # same models trained on one country only
            trc, tec = tr[tr.country == c], te[te.country == c].copy()
            if trc.label.sum() >= MIN_POS:
                local.append(fit_predict(trc, tec, "country-only")[[c for c in tec.columns if "country-only" in c]])
        if local:
            te = te.join(pd.concat(local))
        parts.append(te)
        print(f"rolling fold t={t} done", flush=True)
    d = pd.concat(parts).reset_index(drop=True)
    models = [c for c in d.columns if c.startswith(("Baseline", "Logistic", "XGBoost"))]
    rows = []
    for country in ["all"] + countries:
        for subset in ["all cells", "never-mined cells"]:
            m_ = (d.country == country) if country != "all" else np.ones(len(d), bool)
            if subset == "never-mined cells":
                m_ = m_ & (d.frontier == 1)
            s = d[m_].reset_index(drop=True)
            ms = [m for m in models if s[m].notna().all()]
            npos = int(s.label.sum())
            pt = {m: mean_ap(s, m) for m in ms}
            boot = {m: [] for m in ms}
            if npos >= MIN_POS:
                for w in boot_weights(s, n_boot, rng):
                    for m in ms:
                        boot[m].append(mean_ap(s, m, w))
            dist = np.array(boot["Baseline: distance"])
            last = np.array(boot["Baseline: last year's new mining"])
            for m in ms:
                b, ok, ya = np.array(boot[m]), len(boot[m]) > 0, year_aps(s, m)
                rows.append({"country": country, "subset": subset, "model": m, "PR-AUC": pt[m],
                             "PR-AUC 95% low": np.percentile(b, 2.5) if ok else np.nan,
                             "PR-AUC 95% high": np.percentile(b, 97.5) if ok else np.nan,
                             "lowest year": min(ya), "highest year": max(ya),
                             "gain vs distance": pt[m] - pt["Baseline: distance"],
                             "P(beats distance)": (b > dist).mean() if ok else np.nan,
                             "gain vs last year": pt[m] - pt["Baseline: last year's new mining"],
                             "gain vs last year 95% low": np.percentile(b - last, 2.5) if ok else np.nan,
                             "gain vs last year 95% high": np.percentile(b - last, 97.5) if ok else np.nan,
                             "P(beats last year)": (b > last).mean() if ok else np.nan,
                             "cell-years": len(s), "positives": npos})
        print(f"rolling scored: {country}", flush=True)
    return pd.DataFrame(rows)


def ring(P, countries, n_boot, rng):
    parts = []
    for t in TEST_YEARS:
        in_ring = P.dist_nearest_mining_km <= RING_KM
        tr, te = P[(P.year < t) & in_ring], P[(P.year == t) & in_ring].copy()
        te["Distance"] = -te.dist_nearest_mining_km
        te["Last year's new mining"] = M.last_year_score(te)
        te["Logistic (ring-trained)"] = (M.logit().fit(M.prep(tr, M.FEATS), tr.label)
                                         .predict_proba(M.prep(te, M.FEATS))[:, 1])
        te["XGBoost (ring-trained)"] = (M.mono_xgb(M.FEATS, tr.label).fit(tr[M.FEATS], tr.label)
                                        .predict_proba(te[M.FEATS])[:, 1])
        parts.append(te)
    d = pd.concat(parts).reset_index(drop=True)
    models = ["Distance", "Last year's new mining", "Logistic (ring-trained)", "XGBoost (ring-trained)"]
    rows = []
    for country in ["all"] + countries:
        s = (d if country == "all" else d[d.country == country]).reset_index(drop=True)
        npos = int(s.label.sum())
        pt = {m: mean_ap(s, m) for m in models}
        boot = {m: [] for m in models}
        if npos >= MIN_POS:
            for w in boot_weights(s, n_boot, rng):
                for m in models:
                    boot[m].append(mean_ap(s, m, w))
        pers = np.array(boot["Last year's new mining"])
        for m in models:
            b = np.array(boot[m])
            ok = len(b) > 0
            ys = [g for _, g in s.groupby("year") if 0 < g.label.sum() < len(g)]
            ya = year_aps(s, m)
            rows.append({"country": country, "model": m, "PR-AUC": pt[m],
                         "PR-AUC 95% low": np.percentile(b, 2.5) if ok else np.nan,
                         "PR-AUC 95% high": np.percentile(b, 97.5) if ok else np.nan,
                         "lowest year": min(ya), "highest year": max(ya),
                         "ROC-AUC": np.mean([roc_auc_score(g.label, g[m]) for g in ys]) if ys else np.nan,
                         "gain vs last year": pt[m] - pt["Last year's new mining"],
                         "gain vs last year 95% low": np.percentile(b - pers, 2.5) if ok else np.nan,
                         "gain vs last year 95% high": np.percentile(b - pers, 97.5) if ok else np.nan,
                         "P(beats last year)": (b > pers).mean() if ok else np.nan,
                         "cell-years": len(s), "positives": npos, "base rate": s.label.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--parts", default="stats,rolling,ring")
    a = ap.parse_args()
    parts = a.parts.split(",")

    P = pd.read_parquet(PANEL_V3)
    P = P[P.year <= max(TEST_YEARS)].astype({"label": int})   # later years are for forecast.py only
    P = M.add_blocks(M.add_interactions(P), BLOCK_KM).reset_index(drop=True)
    countries = [c for c in sorted(P.loc[P.label == 1, "country"].unique()) if c != "none"]
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 220, "display.max_columns", 20)

    if "stats" in parts:
        st = ring_stats(P)
        st.to_csv("results/ring_stats.csv", index=False)
        print(st.round(3).to_string(index=False))
    if "rolling" in parts:
        res = rolling(P, countries, a.n_boot, rng)
        res.to_csv("results/rolling_results.csv", index=False)
        print(res.round(3).to_string(index=False))
    if "ring" in parts:
        res = ring(P, countries, a.n_boot, rng)
        res.to_csv("results/ring_results.csv", index=False)
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
