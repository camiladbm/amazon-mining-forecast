"""
Step 8. Tune the XGBoost settings, with a nested evaluation.   python src/tune.py            (~30 min)

Search: the hand-set settings (models.XGB_PARAMS) plus N_CONFIGS random settings (fixed seed), all with the same
19 features and monotone constraints.

Validation scores: each setting is trained on all years before v and scored (PR-AUC, all cells) on feature year v,
for v = 2020..2024 (labels complete). Nothing from 2025 or later is used.

Nested evaluation (so that the evaluation never sees the years used to choose):
  - for each test year t = 2021..2024, choose the setting with the best mean validation PR-AUC over the (up to) two
    years before t, then train it on all years before t and score year t; compare with the hand-set settings.
  - held-out year: choose on v = 2023-2024, train on years before 2025, score 2026 (features 2025), once.

Decision rule, fixed before running: the tuned setting replaces the hand-set one only if the nested evaluation
gains at least +0.005 PR-AUC on all cells (mean over 2021-2024). The 2026 result is reported either way and is not
used to decide.

Outputs (results/): tuning_validation.csv (every setting x validation year), tuning_nested.csv, tuning_summary.txt
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import models as M
from config import HOLDOUT_T, PANEL_V3, TEST_YEARS

N_CONFIGS = 30
MIN_GAIN = 0.005
SPACE = {"max_depth": [2, 3, 4, 5, 6, 8], "learning_rate": [0.02, 0.05, 0.1], "n_estimators": [150, 300, 600, 1000],
         "min_child_weight": [1, 5, 10, 30, 100], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
         "reg_lambda": [1, 5, 20], "pos_weight": ["balanced", "sqrt", "none"]}


def configs():
    rng = np.random.default_rng(0)
    out = [dict(M.XGB_PARAMS)]
    while len(out) < N_CONFIGS + 1:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        if c not in out:
            out.append(c)
    return out


def score(P, cfg, t):
    """Train on years < t, return PR-AUC on feature year t for all cells and never-mined cells."""
    tr, te = P[P.year < t], P[P.year == t]
    p = M.mono_xgb(M.FEATS, tr.label, params=cfg).fit(tr[M.FEATS], tr.label).predict_proba(te[M.FEATS])[:, 1]
    nm = (te.frontier == 1).values
    return average_precision_score(te.label, p), average_precision_score(te.label[nm], p[nm])


def main():
    P = M.add_interactions(pd.read_parquet(PANEL_V3))
    P = P[P.year <= HOLDOUT_T].astype({"label": int})
    C = configs()

    rows = []
    for i, cfg in enumerate(C):
        for v in TEST_YEARS:
            ap_all, ap_nm = score(P, cfg, v)
            rows.append({"config": i, "year": v, "PR-AUC all": ap_all, "PR-AUC never-mined": ap_nm,
                         "params": json.dumps(cfg)})
        print(f"config {i}: mean validation PR-AUC {np.mean([r['PR-AUC all'] for r in rows[-5:]]):.4f}", flush=True)
    V = pd.DataFrame(rows)
    V.to_csv("results/tuning_validation.csv", index=False)
    val = V.pivot(index="config", columns="year", values="PR-AUC all")

    def choose(years):
        return int(val[list(years)].mean(axis=1).idxmax())

    nested = []
    for t in list(TEST_YEARS)[1:]:
        pick = choose([y for y in (t - 2, t - 1) if y in val.columns])
        d = V[(V.year == t) & (V.config.isin([0, pick]))].set_index("config")
        nested.append({"feature year": t, "new mining in": str(t + 1), "chosen config": pick,
                       "hand-set all": d.loc[0, "PR-AUC all"], "tuned all": d.loc[pick, "PR-AUC all"],
                       "hand-set never-mined": d.loc[0, "PR-AUC never-mined"],
                       "tuned never-mined": d.loc[pick, "PR-AUC never-mined"]})
    N = pd.DataFrame(nested)

    pick = choose([HOLDOUT_T - 2, HOLDOUT_T - 1])
    hold_t, hold_h = score(P, C[pick], HOLDOUT_T), score(P, C[0], HOLDOUT_T)
    N = pd.concat([N, pd.DataFrame([{"feature year": HOLDOUT_T, "new mining in": f"{HOLDOUT_T + 1} (held out)",
                                     "chosen config": pick,
                                     "hand-set all": hold_h[0], "tuned all": hold_t[0],
                                     "hand-set never-mined": hold_h[1], "tuned never-mined": hold_t[1]}])])
    N.to_csv("results/tuning_nested.csv", index=False)

    rolling = N[N["feature year"] < HOLDOUT_T]
    gain = (rolling["tuned all"] - rolling["hand-set all"]).mean()
    gain_nm = (rolling["tuned never-mined"] - rolling["hand-set never-mined"]).mean()
    adopt = gain >= MIN_GAIN
    best_all = choose(list(TEST_YEARS)[-2:])
    lines = [N.round(4).to_string(index=False), "",
             f"nested gain, feature years 2021-2024 (mean): all cells {gain:+.4f}, never-mined {gain_nm:+.4f}",
             f"held-out 2026: tuned {hold_t[0]:.4f} vs hand-set {hold_h[0]:.4f} (all); "
             f"{hold_t[1]:.4f} vs {hold_h[1]:.4f} (never-mined)",
             f"decision (gain >= {MIN_GAIN}): {'ADOPT' if adopt else 'KEEP hand-set settings'}",
             f"setting chosen on 2023-2024 (config {best_all}): {json.dumps(C[best_all])}",
             "spread of mean validation PR-AUC across settings: "
             f"{val.mean(axis=1).min():.4f} to {val.mean(axis=1).max():.4f} (hand-set {val.mean(axis=1)[0]:.4f})"]
    open("results/tuning_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
