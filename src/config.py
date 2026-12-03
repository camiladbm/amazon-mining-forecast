"""Shared settings: projection, grid, years and file paths. Run every script from the repository root."""
CRS_M = "ESRI:102033"          # South America Albers Equal Area Conic (meters)
CELL_M = 5000                  # grid cell size: 5 km x 5 km
# Grid origin (lower-left corner, ESRI:102033). It is aligned with the grid of the earlier Peru-only study
# (github.com/camiladbm/peru-mining-forecast), so Peruvian cells are identical in both.
GRID_X0, GRID_Y0 = -2170315.996347379, 1335387.635344041

# Amazon Mining Watch confirms a detection when it is seen again the following year. Detections first seen
# from FIRST_PROVISIONAL on are not confirmed yet; the last year (DATA_END) only covers January-September.
FIRST_PROVISIONAL, DATA_END = 2025, 2026
FIRST_T, LAST_T = 2019, DATA_END  # feature years t in the panel (label = new mining in t + 1; none for DATA_END)
TEST_YEARS = range(2020, 2025)    # rolling evaluation: test on t, train on all years < t
                                  # (labels are confirmed up to t = 2023, provisional for t = 2024)
HOLDOUT_T = 2025                  # held-out test: features 2025 -> new mining in 2026 (never used above)
FORECAST_T = DATA_END             # forecast: features 2026 -> risk of new mining in 2027
RING_KM = 10                      # "near existing mining" ring
BLOCK_KM = 50                     # bootstrap blocks: neighbouring cells are resampled together

RAW = "data/raw"
AMW = f"{RAW}/amw.parquet"
RIVERS = f"{RAW}/ext/HydroRIVERS_v10_sa_shp/HydroRIVERS_v10_sa.shp"
INDIGENOUS = f"{RAW}/raisg_indigenous_territories_2018.geojson"   # RAISG, via WRI (download_data.py)
PROTECTED_DIR = f"{RAW}/raisg_protected_areas"   # optional: RAISG shapefile, registered download (see README)
PANEL_V1 = "data/basin_mining_grid_panel.parquet"      # grid, labels, past mining
PANEL_V2 = "data/basin_mining_grid_panel_v2.parquet"   # + river distances
PANEL_V3 = "data/basin_mining_grid_panel_v3.parquet"   # + river network and mining dynamics


def parse_year(v):
    """Amazon Mining Watch onset field ('2021', '2021-..', or 'Q?YY' style) -> year."""
    s = str(v).strip().upper()
    if s.startswith("Q") and len(s) == 4:
        return 2000 + int(s[2:])
    return int(s[:4])
