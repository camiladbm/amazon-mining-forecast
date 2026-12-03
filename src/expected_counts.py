"""
Step 7. Expected number of cells with new mining, overall and inside indigenous territories.
   python src/expected_counts.py            (~3 min)

The model's scores rank cells; they are not probabilities (class weighting inflates them). Here they are turned
into probabilities (Platt scaling: a logistic regression on the log-odds of the score) using only out-of-sample
predictions, i.e. each year scored by a model trained on earlier years. Summing the probabilities gives an expected
number of cells with new mining, which can be checked against what happened:

1. Leave-one-year-out (2020-2024): calibrate on four years, predict the count of the fifth.
2. Held-out year: calibrate on 2020-2024, predict the count for 2026 (features 2025) and compare with the new
   mining detected in 2026 (January-September only, so a full-year expectation should come out higher).
3. 2027: calibrate on 2020-2024 (complete label years) and sum the probabilities of the 2026 forecast.

4. Partial-year correction: the 2026 features use detections up to September only, while the calibration years are
   complete, so fewer recent detections can pull the 2027 count down. The same situation is rebuilt for 2025
   (features from January-September 2025 vs the full year, same model and calibration); the ratio of the two
   expected counts, per setting, corrects the 2027 count.

Each count is given for all cells, never-mined cells, and cells whose center lies inside an indigenous territory
(RAISG 2018; no data for Suriname), split by the territory's legal status (RECOGNISED below) or, if the optional RAISG protected-areas shapefile is present in
data/raw/raisg_protected_areas/, a protected area. Mining rules inside these areas differ by country (not allowed in
Brazil's indigenous lands, for example, but possible on Peru's native community land), so the counts
describe where mining is expected, not whether it is legal.
The +/- range is the 95% range from chance alone (sum of independent Bernoulli variances); the year-to-year
error in step 1 is the more realistic guide.

Outputs (results/): expected_counts_check.csv, expected_counts_2027.csv, expected_2027_territories.csv
"""
import glob

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import build_grid_dataset as B
import forecast as F
import models as M
from config import FORECAST_T, HOLDOUT_T, INDIGENOUS, PANEL_V3, PROTECTED_DIR, TEST_YEARS

# RAISG status values that mean the territory is officially recognised (titled, registered, approved, created,
# decreed, demarcated). Everything else with a status is a claim or still in process (requested, identified,
# declared but not approved, under self-demarcation, without recognition or demarcation). Guyana's territories
# carry no status in RAISG 2018.
RECOGNISED = {"Titulada", "Registrada no CRI e/ou SPU", "Homologada", "Reservada", "Creado", "Reconocida",
              "Decretada", "Demarcada", "reconhecido oficialmente"}
GROUPS = {"recognised": "inside recognised indigenous territories",
          "not yet recognised": "inside indigenous territories not yet recognised",
          "status not recorded": "inside indigenous territories, status not recorded"}


def out_of_sample_scores(P):
    """Each feature year t scored by a model trained on all years < t (t = 2020 .. FORECAST_T)."""
    parts = []
    for t in list(TEST_YEARS) + [HOLDOUT_T, FORECAST_T]:
        tr = P[P.year < t].astype({"label": int})
        te = P[P.year == t].copy()
        te["score"] = M.mono_xgb(M.FEATS, tr.label).fit(tr[M.FEATS], tr.label).predict_proba(te[M.FEATS])[:, 1]
        parts.append(te)
        print(f"scored t={t}", flush=True)
    return pd.concat(parts, ignore_index=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrator(d):
    return LogisticRegression(C=1e6, max_iter=1000).fit(logit(d.score.values), d.label.astype(int))


def add_areas(cells):
    """Flag cells whose center lies inside an indigenous territory (and a protected area, if available)."""
    pts = gpd.GeoDataFrame(cells[["cell_id"]], geometry=gpd.points_from_xy(cells.lon, cells.lat), crs="EPSG:4326")
    it = gpd.read_file(INDIGENOUS)[["nombre", "pais", "categoria", "status", "geometry"]]
    it["geometry"] = it.geometry.buffer(0)   # repair self-intersections
    blank = it.nombre.fillna("").str.strip() == ""
    it.loc[blank, "nombre"] = "(unnamed) " + it.categoria[blank] + ", " + it.pais[blank]
    j = gpd.sjoin(pts, it, predicate="within", how="left").drop_duplicates("cell_id")
    cells = cells.merge(j[["cell_id", "nombre", "pais", "categoria", "status"]]
                        .rename(columns={"nombre": "territory", "pais": "territory_country",
                                         "categoria": "territory_category", "status": "territory_status"}),
                        on="cell_id", how="left")
    cells["in_indigenous"] = cells.territory.notna()
    status = cells.territory_status.fillna("").str.strip()
    cells["territory_group"] = np.where(~cells.in_indigenous, None,
                                        np.where(status.isin(RECOGNISED), "recognised",
                                                 np.where(status == "", "status not recorded", "not yet recognised")))
    shp = glob.glob(f"{PROTECTED_DIR}/**/*.shp", recursive=True)
    cells["in_protected"] = False
    if shp:
        pa = gpd.read_file(shp[0]).to_crs("EPSG:4326")
        pa["geometry"] = pa.geometry.buffer(0)
        jp = gpd.sjoin(pts, pa[["geometry"]], predicate="within", how="inner")
        cells["in_protected"] = cells.cell_id.isin(jp.cell_id)
        print(f"protected areas: {shp[0]} ({len(pa):,} polygons)")
    else:
        print("protected areas: not available (optional RAISG shapefile not found)")
    cells["in_either"] = cells.in_indigenous | cells.in_protected
    return cells


def subsets(d):
    out = {"all cells": d, "never-mined cells": d[d.frontier == 1],
           "inside indigenous territories": d[d.in_indigenous]}
    for g, name in GROUPS.items():
        out[name] = d[d.territory_group == g]
    if d.in_protected.any():
        out["inside protected areas"] = d[d.in_protected]
        out["inside indigenous territories or protected areas"] = d[d.in_either]
    return out


def summarize(d, p):
    d = d.assign(p=p)
    rows = []
    for name, s in subsets(d).items():
        sd = np.sqrt((s.p * (1 - s.p)).sum())
        rows.append({"setting": name, "expected": s.p.sum(), "95% low (chance)": max(0, s.p.sum() - 1.96 * sd),
                     "95% high (chance)": s.p.sum() + 1.96 * sd,
                     "actual": s.label.sum() if s.label.notna().all() else np.nan})
    return rows


def partial_year_ratios(P, cal):
    """Expected 2026 count from full-year vs January-September 2025 features; ratio full / partial per setting."""
    cells = P[P.year == HOLDOUT_T].sort_values("cell_id").reset_index(drop=True)
    tr = P[P.year < HOLDOUT_T].astype({"label": int})
    model = M.mono_xgb(M.FEATS, tr.label).fit(tr[M.FEATS], tr.label)
    keep_cols = ["cell_id", "label", "frontier", "in_indigenous", "territory_group", "in_protected", "in_either"]
    dxy, dyr, quarter = B.load_detections()
    out = {}
    for name, keep in [("full", np.ones(len(dyr), bool)), ("partial", ~((dyr == HOLDOUT_T) & (quarter == 4)))]:
        f = F.year_features(cells, dxy[keep], dyr[keep], HOLDOUT_T).merge(cells[keep_cols], on="cell_id")
        p = cal.predict_proba(logit(model.predict_proba(f[M.FEATS])[:, 1]))[:, 1]
        out[name] = {r["setting"]: r["expected"] for r in summarize(f, p)}
    r = pd.DataFrame(out)
    r["ratio full / partial"] = r.full / r.partial
    return r.rename_axis("setting").reset_index()


def main():
    P = M.add_interactions(pd.read_parquet(PANEL_V3))
    cells = add_areas(P[P.year == FORECAST_T][["cell_id", "lon", "lat"]])
    P = P.merge(cells.drop(columns=["lon", "lat"]), on="cell_id", how="left")
    S = out_of_sample_scores(P)

    checks = []
    rolling = S[S.year.isin(TEST_YEARS)]
    for t in TEST_YEARS:   # 1. leave one year out
        cal = calibrator(rolling[rolling.year != t])
        d = rolling[rolling.year == t]
        for r in summarize(d, cal.predict_proba(logit(d.score.values))[:, 1]):
            checks.append({"check": "leave one year out", "feature year": t, "new mining in": t + 1, **r})
    cal = calibrator(rolling)   # 2. held-out year
    d = S[S.year == HOLDOUT_T]
    for r in summarize(d, cal.predict_proba(logit(d.score.values))[:, 1]):
        checks.append({"check": "held-out year (Jan-Sep 2026 only)", "feature year": HOLDOUT_T,
                       "new mining in": HOLDOUT_T + 1, **r})
    checks = pd.DataFrame(checks)
    checks["error %"] = 100 * (checks.expected - checks.actual) / checks.actual
    checks.to_csv("results/expected_counts_check.csv", index=False)

    cal = calibrator(rolling)   # 3. 2027 (2020-2024: complete label years; 2026 covers Jan-Sep only)
    ratios = partial_year_ratios(P, cal)   # 4. partial-year correction
    ratios.to_csv("results/partial_year_count_check.csv", index=False)
    f = S[S.year == FORECAST_T].copy()
    f["p"] = cal.predict_proba(logit(f.score.values))[:, 1]
    rows = [{"country": "all", **r} for r in summarize(f, f.p)]
    for c, g in f.groupby("country"):
        if c != "none":
            rows += [{"country": c, **r} for r in summarize(g, g.p) if r["setting"] != "never-mined cells"]
    exp = pd.DataFrame(rows).drop(columns="actual")
    exp = exp.merge(ratios[["setting", "ratio full / partial"]], on="setting", how="left")
    for c in ["expected", "95% low (chance)", "95% high (chance)"]:
        exp[c + ", corrected"] = exp[c] * exp["ratio full / partial"].fillna(1)
    exp.to_csv("results/expected_counts_2027.csv", index=False)

    t = (f[f.in_indigenous].groupby(["territory", "territory_country", "territory_category", "territory_status",
                                      "territory_group"])
         .agg(cells=("cell_id", "size"), cells_with_mining_by_2026=("mining_present", "sum"),
              expected_new_mining_cells_2027=("p", "sum"))
         .reset_index().sort_values("expected_new_mining_cells_2027", ascending=False))
    t.round(2).to_csv("results/expected_2027_territories.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(checks.round(1).to_string(index=False))
    print(ratios.round(3).to_string(index=False))
    print(exp[exp.country == "all"].round(1).to_string(index=False))
    print(exp[(exp.country != "all") & exp.setting.str.startswith("inside")].round(1).to_string(index=False))
    print(t.head(15).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
