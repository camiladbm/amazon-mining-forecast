"""
Step 6. Held-out test and forecast.   python src/forecast.py            (~3 min)

1. Held-out test (a year never used in evaluate.py): train on feature years 2019-2024, rank cells from their
   2025 features, and score the ranking against new mining detected in 2026. The 2025 features use Amazon
   Mining Watch's provisional (not yet confirmed) 2025 detections, as a real forecast made at the end of 2025
   would. 2026 detections are provisional too and cover January-September only.
   PR-AUC for all cells and never-mined cells, basin-wide and by country, against distance and last year's new
   mining, with a 50 km block bootstrap. Also the share of new mining caught in the top 1% of cells.
2. Forecast: train on feature years 2019-2025, rank every cell by its risk of new mining in 2027 from its 2026
   features (detections up to September 2026).

Outputs: results/holdout_2026.csv, results/forecast_2027_top5pct.csv (the 5% highest-risk cells),
results/forecast_2027_map.png. The risk score ranks cells; it is not a calibrated probability.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import models as M
from config import BLOCK_KM, CRS_M, FORECAST_T, HOLDOUT_T, PANEL_V3, RAW
from evaluate import MIN_POS, boot_weights, mean_ap

N_BOOT = 200
# risk tiers for the map: share of cells, darkest = highest risk (ordinal blue ramp, light -> dark)
TIERS = [(0.01, "Top 1%", "#0e3d7e"), (0.05, "Top 1-5%", "#2370cd"), (0.10, "Top 5-10%", "#84b9f3")]
REST, BORDER = "#e6e6e6", "#8c8c8c"


def fit(train):
    return M.mono_xgb(M.FEATS, train.label).fit(train[M.FEATS], train.label)


def holdout(P, rng):
    tr = P[P.year < HOLDOUT_T].astype({"label": int})
    te = P[P.year == HOLDOUT_T].astype({"label": int}).reset_index(drop=True)
    te["Distance"] = -te.dist_nearest_mining_km
    te["Last year's new mining"] = M.last_year_score(te)
    te["XGBoost"] = fit(tr).predict_proba(te[M.FEATS])[:, 1]
    models = ["Distance", "Last year's new mining", "XGBoost"]
    countries = [c for c in sorted(te.loc[te.label == 1, "country"].unique()) if c != "none"]
    rows = []
    for country in ["all"] + countries:
        for subset in ["all cells", "never-mined cells"]:
            s = te if country == "all" else te[te.country == country]
            s = (s[s.frontier == 1] if subset == "never-mined cells" else s).reset_index(drop=True)
            npos = int(s.label.sum())
            if npos == 0:
                continue
            pt = {m: mean_ap(s, m) for m in models}
            boot = {m: [] for m in models}
            if npos >= MIN_POS:
                for w in boot_weights(s, N_BOOT, rng):
                    for m in models:
                        boot[m].append(mean_ap(s, m, w))
            k = max(1, round(0.01 * len(s)))
            for m in models:
                b, ok = np.array(boot[m]), len(boot[m]) > 0
                g = {ref: b - np.array(boot[ref]) for ref in models[:2]} if ok else {}
                rows.append({"country": country, "subset": subset, "model": m, "PR-AUC": pt[m],
                             "PR-AUC 95% low": np.percentile(b, 2.5) if ok else np.nan,
                             "PR-AUC 95% high": np.percentile(b, 97.5) if ok else np.nan,
                             "P(beats distance)": (g["Distance"] > 0).mean() if ok else np.nan,
                             "P(beats last year)": (g["Last year's new mining"] > 0).mean() if ok else np.nan,
                             "share caught in top 1% of cells": s.nlargest(k, m).label.sum() / npos,
                             "cells": len(s), "positives": npos, "base rate": npos / len(s)})
    return pd.DataFrame(rows)


def forecast(P):
    tr = P[P.year < FORECAST_T].astype({"label": int})
    te = P[P.year == FORECAST_T].reset_index(drop=True)
    te["risk"] = fit(tr).predict_proba(te[M.FEATS])[:, 1]
    te["rank"] = te.risk.rank(ascending=False, method="first").astype(int)
    te["top_percent"] = 100 * te["rank"] / len(te)
    return te


def draw_map(f, path):
    xy = gpd.GeoSeries(gpd.points_from_xy(f.lon, f.lat), crs="EPSG:4326").to_crs(CRS_M)
    x, y = xy.x.values, xy.y.values
    color = np.full(len(f), REST, dtype=object)
    for share, _, c in reversed(TIERS):
        color[f.top_percent.values <= 100 * share] = c
    order = np.argsort(f.risk.values)   # highest risk drawn last, on top
    ctry = gpd.read_file(f"{RAW}/ne_10m_admin_0_countries.geojson")
    ctry = ctry[ctry.CONTINENT == "South America"].to_crs(CRS_M)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    ax.scatter(x[order], y[order], c=color[order], s=0.6, marker="s", linewidths=0)
    ctry.boundary.plot(ax=ax, color=BORDER, linewidth=0.5)
    pad = 150_000
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_aspect("equal")
    handles = [Patch(color=c, label=lab) for _, lab, c in TIERS] + [Patch(color=REST, label="Other cells")]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9, title="Risk rank (5 km cells)",
              title_fontsize=9, alignment="left")
    fig.text(0.03, 0.965, f"Where new gold mining is most likely in {FORECAST_T + 1}", fontsize=14,
             weight="bold", va="top")
    fig.text(0.03, 0.925, f"Each 5 km cell ranked by XGBoost, trained on Amazon Mining Watch detections "
             f"2018 to September {FORECAST_T}. Country borders: Natural Earth.", fontsize=8.5, color="#555555",
             va="top")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)
    fig.savefig(path)
    plt.close(fig)


def main():
    P = pd.read_parquet(PANEL_V3)
    P = M.add_blocks(M.add_interactions(P), BLOCK_KM)
    pd.set_option("display.width", 220, "display.max_columns", 20)

    res = holdout(P, np.random.default_rng(0))
    res.to_csv("results/holdout_2026.csv", index=False)
    print(res.round(3).to_string(index=False))

    f = forecast(P)
    cols = ["rank", "top_percent", "cell_id", "country", "lon", "lat", "risk", "mining_present",
            "dist_nearest_mining_km"]
    f.loc[f.top_percent <= 5, cols].sort_values("rank").round({"risk": 5, "top_percent": 3}).to_csv(
        "results/forecast_2027_top5pct.csv", index=False)
    draw_map(f, "results/forecast_2027_map.png")
    top = f[f.top_percent <= 1]
    print(f"\nforecast {FORECAST_T + 1}: top 1% = {len(top):,} cells; "
          f"{(top.mining_present == 0).mean():.0%} of them never mined so far; top 5%: "
          f"{(f[f.top_percent <= 5].mining_present == 0).mean():.0%} never mined; top 1% by country:")
    print(top.country.value_counts().to_string())


if __name__ == "__main__":
    main()
