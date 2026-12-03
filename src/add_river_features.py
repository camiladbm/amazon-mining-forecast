"""
Step 3. Add distances to rivers.   python src/add_river_features.py

  dist_river_km          distance to any river reach (HydroRIVERS, catchment >= 10 km2)
  dist_river_10cms_km    distance to a river with average flow >= 10 m3/s
  dist_river_100cms_km   distance to a river with average flow >= 100 m3/s (large rivers)

data/basin_mining_grid_panel.parquet -> data/basin_mining_grid_panel_v2.parquet
"""
import geopandas as gpd
import pandas as pd
from scipy.spatial import cKDTree
from shapely import get_coordinates

from config import CRS_M, PANEL_V1, PANEL_V2, RIVERS


def vertex_tree(geoms):
    """KD-tree over all vertices of the (densified) river lines, in meters."""
    return cKDTree(get_coordinates(geoms.to_crs(CRS_M).segmentize(500).values))


def main():
    p = pd.read_parquet(PANEL_V1)
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].reset_index(drop=True)
    pts = gpd.GeoDataFrame(cells, geometry=gpd.points_from_xy(cells.lon, cells.lat), crs="EPSG:4326")
    xy = get_coordinates(pts.to_crs(CRS_M).geometry.values)

    # bounding box padded by 1 degree so edge cells still see nearby rivers
    bbox = (cells.lon.min() - 1, cells.lat.min() - 1, cells.lon.max() + 1, cells.lat.max() + 1)
    rv = gpd.read_file(RIVERS, bbox=bbox)
    print(f"river reaches: {len(rv):,}")
    for name, sub in [("dist_river_km", rv), ("dist_river_10cms_km", rv[rv.DIS_AV_CMS >= 10]),
                      ("dist_river_100cms_km", rv[rv.DIS_AV_CMS >= 100])]:
        cells[name] = (vertex_tree(sub.geometry).query(xy)[0] / 1000).round(2)

    out = p.merge(cells.drop(columns=["lon", "lat"]), on="cell_id", how="left")
    out.to_parquet(PANEL_V2, index=False)
    print(f"saved {PANEL_V2}: {out.shape}")
    print(cells.describe().T.round(2))


if __name__ == "__main__":
    main()
