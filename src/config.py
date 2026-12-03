"""Shared settings: projection, grid, years and file paths. Run every script from the repository root."""
CRS_M = "ESRI:102033"          # South America Albers Equal Area Conic (meters)
CELL_M = 5000                  # grid cell size: 5 km x 5 km
# Grid origin (lower-left corner, ESRI:102033). It is aligned with the grid of the earlier Peru-only study
# (github.com/camiladbm/peru-mining-forecast), so Peruvian cells are identical in both.
GRID_X0, GRID_Y0 = -2170315.996347379, 1335387.635344041

FIRST_T, LAST_T = 2019, 2024   # feature years t in the panel (label = new mining in t + 1)
PROVISIONAL_YEAR = 2025        # Amazon Mining Watch detections first seen in 2025 are not yet confirmed
TEST_YEARS = range(2020, 2025) # rolling evaluation: test on t, train on all years < t
RING_KM = 10                   # "near existing mining" ring

RAW = "data/raw"
AMW = f"{RAW}/amw.parquet"
RIVERS = f"{RAW}/ext/HydroRIVERS_v10_sa_shp/HydroRIVERS_v10_sa.shp"
PANEL_V1 = "data/basin_mining_grid_panel.parquet"      # grid, labels, past mining
PANEL_V2 = "data/basin_mining_grid_panel_v2.parquet"   # + river distances
PANEL_V3 = "data/basin_mining_grid_panel_v3.parquet"   # + river network and mining dynamics


def parse_year(v):
    """Amazon Mining Watch onset field ('2021', '2021-..', or 'Q?YY' style) -> year."""
    s = str(v).strip().upper()
    if s.startswith("Q") and len(s) == 4:
        return 2000 + int(s[2:])
    return int(s[:4])
