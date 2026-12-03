"""
Step 6. Held-out test, forecast and case study.   python src/forecast.py            (~6 min)

1. Held-out test (a year never used in evaluate.py): train on feature years 2019-2024, rank cells from their
   2025 features, and score the ranking against new mining detected in 2026. The 2025 features use Amazon
   Mining Watch's provisional (not yet confirmed) 2025 detections, as a real forecast made at the end of 2025
   would. 2026 detections are provisional too and cover January-September only.
   PR-AUC for all cells and never-mined cells, basin-wide and by country, against distance and last year's new
   mining, with a 50 km block bootstrap. Also the share of new mining caught in the top 1% of cells.
2. Partial-year check: the 2027 forecast uses 2026 detections up to September only, while training years are
   complete. To measure what a missing last quarter costs, the 2025 features are rebuilt without October-December
   2025 detections and the held-out test is repeated.
3. Forecast: train on feature years 2019-2025 and rank every cell by its risk of new mining in 2027 from its 2026
   features; also a separate ranking of never-mined cells only (where mining would appear for the first time).
4. Case study (Madre de Dios, Peru): the held-out forecast made from 2025 features next to the new mining that
   was detected in 2026.

The risk score ranks cells; it is not a calibrated probability.
Outputs (results/): holdout_2026.csv, partial_year_check.csv, forecast_2027_top5pct.csv,
forecast_2027_never_mined_top1pct.csv, forecast_2027_map.png, forecast_2027_never_mined_map.png,
case_study_madre_de_dios.png, case_study_madre_de_dios.csv
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from sklearn.metrics import average_precision_score

import add_dynamic_features as D
import build_grid_dataset as B
import models as M
from config import BLOCK_KM, CELL_M, CRS_M, FORECAST_T, HOLDOUT_T, PANEL_V3, RAW, RIVERS
from evaluate import MIN_POS, boot_weights, mean_ap

N_BOOT = 200
RIVER_COLS = ["dist_river_km", "dist_river_10cms_km", "dist_river_100cms_km"]
# risk tiers: share of ranked cells, darkest = highest risk (ordinal blue ramp, light -> dark)
TIERS = [(0.01, "Top 1%", "#0e3d7e"), (0.05, "Top 1-5%", "#2370cd"), (0.10, "Top 5-10%", "#84b9f3")]
REST, MINED, BORDER, INK, MUTED = "#e6e6e6", "#9e9e9e", "#8c8c8c", "#1a1a1a", "#555555"
# Madre de Dios gold-mining corridor (Huepetuhe, Delta 1, La Pampa, Inambari), lon/lat
CASE_BOX, CASE_NAME = (-71.4, -13.6, -69.0, -12.2), "Madre de Dios, Peru"


def fit(train):
    return M.mono_xgb(M.FEATS, train.label).fit(train[M.FEATS], train.label)


def add_rank(df, col="risk"):
    df["rank"] = df[col].rank(ascending=False, method="first").astype(int)
    df["top_percent"] = 100 * df["rank"] / len(df)
    return df


def holdout(P, rng):
    tr = P[P.year < HOLDOUT_T].astype({"label": int})
    te = P[P.year == HOLDOUT_T].astype({"label": int}).reset_index(drop=True)
    model = fit(tr)
    te["Distance"] = -te.dist_nearest_mining_km
    te["Last year's new mining"] = M.last_year_score(te)
    te["XGBoost"] = model.predict_proba(te[M.FEATS])[:, 1]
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
    return pd.DataFrame(rows), te, model


def year_features(cells, dxy, dyr, t):
    """All model features for feature year t, rebuilt from the given detections (cells: one row per cell)."""
    cxy = np.column_stack(Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
                          .transform(cells.lon.values, cells.lat.values))
    cnt = B.cell_counts(cells.cell_id, cxy, dxy, dyr)
    f = B.past_mining_features(cells[["cell_id", "country", "lon", "lat"]], cxy, dxy, dyr, cnt, t)
    bbox = (cells.lon.min() - 1, cells.lat.min() - 1, cells.lon.max() + 1, cells.lat.max() + 1)
    f = f.merge(D.dynamic_features(cells.cell_id.values, cxy, dxy, dyr, [t], bbox), on=["cell_id", "year"])
    return M.add_interactions(f.merge(cells[["cell_id"] + RIVER_COLS], on="cell_id"))


def partial_year_check(P, model):
    """Held-out PR-AUC with 2025 features from all of 2025 vs from January-September 2025 only."""
    cells = P[P.year == HOLDOUT_T].sort_values("cell_id").reset_index(drop=True)
    truth = cells[["cell_id", "label", "frontier"]].astype({"label": int})
    dxy, dyr, quarter = B.load_detections()
    rows = []
    for name, keep in [("full year 2025", np.ones(len(dyr), bool)),
                       ("January-September 2025 only", ~((dyr == HOLDOUT_T) & (quarter == 4)))]:
        f = year_features(cells, dxy[keep], dyr[keep], HOLDOUT_T).merge(truth, on="cell_id")
        f["risk"] = model.predict_proba(f[M.FEATS])[:, 1]
        for subset, s in [("all cells", f), ("never-mined cells", f[f.frontier == 1])]:
            rows.append({"2025 features from": name, "subset": subset,
                         "XGBoost PR-AUC": average_precision_score(s.label, s.risk),
                         "last year's new mining PR-AUC": average_precision_score(s.label, M.last_year_score(s)),
                         "2025 detections used": int(keep[dyr == HOLDOUT_T].sum())})
        print(f"partial-year check: {name} done", flush=True)
    return pd.DataFrame(rows)


def forecast(P):
    tr = P[P.year < FORECAST_T].astype({"label": int})
    te = P[P.year == FORECAST_T].reset_index(drop=True)
    te["risk"] = fit(tr).predict_proba(te[M.FEATS])[:, 1]
    return add_rank(te)


def projected(df):
    xy = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326").to_crs(CRS_M)
    return xy.x.values, xy.y.values


def tier_colors(top_percent, rest=REST):
    color = np.full(len(top_percent), rest, dtype=object)
    for share, _, c in reversed(TIERS):
        color[np.asarray(top_percent) <= 100 * share] = c
    return color


def basin_map(x, y, color, order, handles, legend_title, title, subtitle, path):
    ctry = gpd.read_file(f"{RAW}/ne_10m_admin_0_countries.geojson")
    ctry = ctry[ctry.CONTINENT == "South America"].to_crs(CRS_M)
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    ax.scatter(x[order], y[order], c=color[order], s=0.6, marker="s", linewidths=0)
    ctry.boundary.plot(ax=ax, color=BORDER, linewidth=0.5)
    pad = 150_000
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    style_axes(ax)
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9, title=legend_title,
              title_fontsize=9, alignment="left")
    titles(fig, title, subtitle)
    fig.savefig(path)
    plt.close(fig)


def style_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_aspect("equal")


def titles(fig, title, subtitle):
    fig.text(0.03, 0.965, title, fontsize=14, weight="bold", va="top", color=INK)
    fig.text(0.03, 0.925, subtitle, fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)


def forecast_maps(f):
    x, y = projected(f)
    handles = [Patch(color=c, label=lab) for _, lab, c in TIERS]
    sub = (f"Each 5 km cell ranked by XGBoost, trained on Amazon Mining Watch detections 2018 to September "
           f"{FORECAST_T}. Country borders: Natural Earth.")
    basin_map(x, y, tier_colors(f.top_percent), np.argsort(f.risk.values),
              handles + [Patch(color=REST, label="Other cells")], "Risk rank (5 km cells)",
              f"Where new gold mining is most likely in {FORECAST_T + 1}", sub, "results/forecast_2027_map.png")
    never = f.frontier.values == 1
    color = np.where(never, tier_colors(f.never_mined_top_percent.fillna(100)), MINED)
    order = np.lexsort((f.risk.values, never))   # already-mined cells first, then never-mined by risk
    basin_map(x, y, color, order,
              handles + [Patch(color=REST, label="Other never-mined cells"),
                         Patch(color=MINED, label="Already mined")],
              "Risk rank among never-mined cells",
              f"Where gold mining could appear for the first time in {FORECAST_T + 1}", sub,
              "results/forecast_2027_never_mined_map.png")


def case_study(te):
    """Held-out forecast (2025 features) vs new mining detected in 2026, inside CASE_BOX."""
    te = add_rank(te.copy(), "XGBoost")   # basin-wide rank
    x0, y0, x1, y1 = CASE_BOX
    s = te[te.lon.between(x0, x1) & te.lat.between(y0, y1)].copy()
    x, y = projected(s)
    sq = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=CRS_M).buffer(CELL_M / 2, cap_style="square")
    cells = gpd.GeoDataFrame(s.reset_index(drop=True), geometry=sq.values, crs=CRS_M)
    cells["color"] = tier_colors(cells.top_percent)
    rv = gpd.read_file(RIVERS, bbox=CASE_BOX)
    rv = rv[rv.DIS_AV_CMS >= 100].to_crs(CRS_M)
    ctry = gpd.read_file(f"{RAW}/ne_10m_admin_0_countries.geojson", bbox=CASE_BOX).to_crs(CRS_M)

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    cells.plot(ax=ax, color=cells.color, edgecolor="white", linewidth=0.3)
    rv.plot(ax=ax, color=MUTED, linewidth=0.8)
    ctry.boundary.plot(ax=ax, color=BORDER, linewidth=0.6)
    hit = cells[cells.label == 1]
    hit.boundary.plot(ax=ax, color="#e8590c", linewidth=1.4)
    bx0, by0, bx1, by1 = cells.total_bounds
    ax.set_xlim(bx0, bx1)
    ax.set_ylim(by0, by1)
    style_axes(ax)
    handles = ([Patch(color=c, label=lab + " (basin-wide)") for _, lab, c in TIERS]
               + [Patch(color=REST, label="Other cells"),
                  Patch(facecolor="none", edgecolor="#e8590c", linewidth=1.4, label="New mining detected in 2026"),
                  Line2D([], [], color=MUTED, linewidth=0.8, label="Large rivers (>= 100 m3/s)")])
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5,
              title="Forecast risk rank", title_fontsize=9, alignment="left")
    fig.text(0.03, 0.965, f"{CASE_NAME}: forecast for 2026 vs what happened", fontsize=14, weight="bold",
             va="top", color=INK)
    fig.text(0.03, 0.915, "Risk ranked from 2025 data by a model trained on detections up to 2025.\n"
             "Outlines: cells where Amazon Mining Watch detected new mining in 2026 (January-September).",
             fontsize=8.5, color=MUTED, va="top", linespacing=1.4)
    fig.subplots_adjust(left=0.02, right=0.72, bottom=0.02, top=0.84)
    fig.savefig("results/case_study_madre_de_dios.png")
    plt.close(fig)

    pos = s[s.label == 1]
    stats = {"cells in area": len(s), "cells with new mining in 2026": len(pos),
             "of which never mined before": int((pos.frontier == 1).sum())}
    for share, _, _ in TIERS:
        pct = f"{100 * share:g}%"
        stats[f"area cells in basin top {pct}"] = int((s.top_percent <= 100 * share).sum())
        stats[f"new-mining cells in basin top {pct}"] = int((pos.top_percent <= 100 * share).sum())
    out = pd.DataFrame([stats])
    out.to_csv("results/case_study_madre_de_dios.csv", index=False)
    return out


def main():
    P = pd.read_parquet(PANEL_V3)
    P = M.add_blocks(M.add_interactions(P), BLOCK_KM)
    pd.set_option("display.width", 220, "display.max_columns", 20)

    res, te, model = holdout(P, np.random.default_rng(0))
    res.to_csv("results/holdout_2026.csv", index=False)
    print(res[res.country == "all"].round(3).to_string(index=False))

    chk = partial_year_check(P, model)
    chk.to_csv("results/partial_year_check.csv", index=False)
    print(chk.round(3).to_string(index=False))

    print(case_study(te).T.to_string())

    f = forecast(P)
    never = f[f.frontier == 1].copy()
    never = add_rank(never)
    f = f.merge(never[["cell_id", "top_percent"]].rename(columns={"top_percent": "never_mined_top_percent"}),
                on="cell_id", how="left")
    cols = ["rank", "top_percent", "cell_id", "country", "lon", "lat", "risk", "mining_present",
            "dist_nearest_mining_km"]
    f.loc[f.top_percent <= 5, cols].sort_values("rank").round({"risk": 5, "top_percent": 3}).to_csv(
        "results/forecast_2027_top5pct.csv", index=False)
    ncols = ["rank", "top_percent", "cell_id", "country", "lon", "lat", "risk", "dist_nearest_mining_km",
             "river_net_dist_mining_km"]
    never.loc[never.top_percent <= 1, ncols].sort_values("rank").round({"risk": 5, "top_percent": 3}).to_csv(
        "results/forecast_2027_never_mined_top1pct.csv", index=False)
    forecast_maps(f)
    top = f[f.top_percent <= 1]
    ntop = never[never.top_percent <= 1]
    print(f"\nforecast {FORECAST_T + 1}: top 1% = {len(top):,} cells, "
          f"{(top.mining_present == 0).mean():.0%} never mined; top 5%: "
          f"{(f[f.top_percent <= 5].mining_present == 0).mean():.0%} never mined")
    print(f"never-mined top 1% = {len(ntop):,} cells; median distance to mining "
          f"{ntop.dist_nearest_mining_km.median():.1f} km; by country:")
    print(ntop.country.value_counts().to_string())


if __name__ == "__main__":
    main()
