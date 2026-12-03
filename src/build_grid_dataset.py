"""
Step 2. Build the 5 km grid-cell x year panel.   python src/build_grid_dataset.py

One row = one 5 km x 5 km cell inside the Amazon Mining Watch coverage area in feature year t.
Features use detections with onset <= t; the label says whether new mining was first detected in the cell
in year t+1. Each cell carries its country (cell center in Natural Earth borders).

Feature years 2019-2026; the label is missing for 2026 (no 2027 data yet).

Past-mining features
  mining_present            any detection in the cell up to t
  new_mining_t              detections in the cell with onset t
  new_mining_within_10km_t  detections with onset t within 10 km
  mined_within_10km         detections up to t within 10 km
  dist_nearest_mining_km    distance to the nearest detection up to t
Also: frontier (1 if the cell was never mined up to t), label, new_mining_next_year, label_is_provisional.

Output: data/basin_mining_grid_panel.parquet
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from config import (AMW, CELL_M, CRS_M, DATA_END, FIRST_PROVISIONAL, FIRST_T, GRID_X0, GRID_Y0, LAST_T,
                    PANEL_V1, RAW, parse_year)


def load_detections():
    """Detection points (one point inside each polygon), onset year and onset quarter (0 if only the year is
    known: detections up to 2024 carry an onset year, provisional ones from 2025 an onset quarter)."""
    det = gpd.read_parquet(AMW)
    det["year"] = det["onset"].map(parse_year)
    det = det[(det.status == "confirmed") | (det.year >= FIRST_PROVISIONAL)].to_crs(CRS_M)
    pts = det.geometry.representative_point()
    onset = det.onset.astype(str).str.upper()
    quarter = np.where(onset.str.startswith("Q"), onset.str[1].map(lambda c: int(c) if c.isdigit() else 0), 0)
    return np.column_stack([pts.x, pts.y]), det.year.values.astype(int), quarter.astype(int)


def cell_counts(cell_ids, cxy, dxy, dyr):
    """Detections per cell and onset year (each detection goes to the nearest cell center)."""
    dd, idx = cKDTree(cxy).query(dxy, k=1, distance_upper_bound=CELL_M * 0.75)
    inside = np.isfinite(dd)
    return (pd.DataFrame({"cell_id": idx[inside], "year": dyr[inside]})
            .groupby(["cell_id", "year"]).size().unstack(fill_value=0)
            .reindex(index=cell_ids, columns=range(2018, DATA_END + 1), fill_value=0))


def past_mining_features(base, cxy, dxy, dyr, cnt, t):
    """Past-mining features for feature year t (uses detections with onset <= t only)."""
    cum = cnt.cumsum(axis=1)
    upto, new = dyr <= t, dyr == t
    tree_all, tree_new = cKDTree(dxy[upto]), cKDTree(dxy[new])
    df = base.copy()
    df["year"] = t
    df["mining_present"] = (cum[t].values > 0).astype(int)
    df["new_mining_t"] = cnt[t].values
    df["new_mining_within_10km_t"] = tree_new.query_ball_point(cxy, r=10_000, return_length=True)
    df["mined_within_10km"] = tree_all.query_ball_point(cxy, r=10_000, return_length=True)
    df["dist_nearest_mining_km"] = (tree_all.query(cxy, k=1)[0] / 1000).round(2)
    return df


def main():
    dxy, dyr, _ = load_detections()

    # Grid of cell centers inside the Amazon Mining Watch coverage area
    area = gpd.read_file(f"{RAW}/Amazon_ACA.geojson").to_crs(CRS_M).union_all()
    _, _, x1, y1 = area.bounds
    xs = np.arange(GRID_X0, x1, CELL_M) + CELL_M / 2
    ys = np.arange(GRID_Y0, y1, CELL_M) + CELL_M / 2
    X, Y = np.meshgrid(xs, ys)
    shapely.prepare(area)
    keep = shapely.contains_xy(area, X.ravel(), Y.ravel())
    cen = gpd.GeoDataFrame(geometry=gpd.points_from_xy(X.ravel()[keep], Y.ravel()[keep]), crs=CRS_M)
    ctry = gpd.read_file(f"{RAW}/ne_10m_admin_0_countries.geojson")[["NAME", "geometry"]]
    ctry = ctry.rename(columns={"NAME": "country"}).to_crs(CRS_M)
    cen = gpd.sjoin(cen, ctry, predicate="within", how="left").drop(columns="index_right")
    cen["country"] = cen.country.fillna("none")  # a few coastal/border cells fall between polygons
    cen = cen.drop_duplicates(subset="geometry").reset_index(drop=True)
    cen["cell_id"] = np.arange(len(cen))
    cxy = np.column_stack([cen.geometry.x, cen.geometry.y])
    ll = cen.to_crs("EPSG:4326")
    cen["lon"], cen["lat"] = ll.geometry.x.round(4), ll.geometry.y.round(4)
    print(f"cells: {len(cen):,}")

    cnt = cell_counts(cen.cell_id, cxy, dxy, dyr)
    cum = cnt.cumsum(axis=1)
    base = cen[["cell_id", "country", "lon", "lat"]]
    rows = []
    for t in range(FIRST_T, LAST_T + 1):
        df = past_mining_features(base, cxy, dxy, dyr, cnt, t)
        if t < DATA_END:
            df["new_mining_next_year"] = cnt[t + 1].values
            df["label"] = (df.new_mining_next_year > 0).astype(int)
        else:  # forecast year: outcome not known yet
            df["new_mining_next_year"], df["label"] = np.nan, np.nan
        df["frontier"] = (cum[t].values == 0).astype(int)  # cell never mined up to t
        df["label_is_provisional"] = int(t + 1 >= FIRST_PROVISIONAL)
        rows.append(df)

    panel = pd.concat(rows, ignore_index=True)
    panel.to_parquet(PANEL_V1, index=False)
    print(f"saved {PANEL_V1}: {len(panel):,} rows")
    print(panel.groupby("year").agg(positives=("label", "sum"), share=("label", "mean")))


if __name__ == "__main__":
    main()
