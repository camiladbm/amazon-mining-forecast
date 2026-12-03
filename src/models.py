"""Feature lists and model definitions shared by the evaluation."""
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAST_MINING = ["mining_present", "new_mining_t", "new_mining_within_10km_t", "mined_within_10km",
               "dist_nearest_mining_km"]
DYNAMICS = ["dist_recent_mining_km", "mined_0_5km", "mined_5_10km", "mined_10_20km",
            "new_within_10km_lag1", "growth_20km_2yr"]
RIVER_NET = ["river_net_dist_mining_km", "dist_downstream_of_mining_km", "dist_upstream_of_mining_km",
             "river_net_dist_recent_km", "cell_to_reach_km"]
RIVERS = ["dist_river_km", "dist_river_10cms_km", "dist_river_100cms_km"]
# The full model drops mined_within_10km: it equals mined_0_5km + mined_5_10km (DYNAMICS).
FEATS = ([c for c in PAST_MINING if c != "mined_within_10km"] + DYNAMICS + RIVER_NET + RIVERS
         + ["near_mining_x_river"])   # 19 features

# Monotone constraints for XGBoost: -1 = lower value means more likely, +1 = higher value means more likely
NEG = {"dist_nearest_mining_km", "dist_recent_mining_km", "river_net_dist_mining_km",
       "dist_downstream_of_mining_km", "dist_upstream_of_mining_km", "river_net_dist_recent_km",
       "dist_river_10cms_km"}
POS = {"mining_present", "new_mining_t", "new_mining_within_10km_t", "mined_within_10km", "mined_0_5km",
       "mined_5_10km", "mined_10_20km", "new_within_10km_lag1", "near_mining_x_river"}


def add_interactions(p):
    """Close to mining x close to a river with >= 10 m3/s flow (1 at both, ~0.37 at 10 km / 5 km)."""
    p["near_mining_x_river"] = np.exp(-p.dist_nearest_mining_km / 10) * np.exp(-p.dist_river_10cms_km / 5)
    return p


def last_year_score(df):
    """Simple rule: rank cells by new mining in the cell in year t, then new mining within 10 km, then distance."""
    return df.new_mining_t + df.new_mining_within_10km_t * 1e-3 - df.dist_nearest_mining_km * 1e-6


def add_blocks(p, block_km):
    """Square blocks of block_km x block_km (by projected cell center), used to resample neighbours together."""
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:102033", always_xy=True).transform(p.lon.values, p.lat.values)
    b = block_km * 1000
    p["block_id"] = (x // b).astype(int) * 100_000 + (y // b).astype(int)
    return p


def prep(df, cols):
    """Inputs for logistic regression: signed log of distances and counts."""
    X = df[cols].astype(float).copy()
    for c in cols:
        if c.endswith("_km") or c.startswith(("mined", "new_", "growth")):
            X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=4000, C=0.5, class_weight="balanced"))


# Hand-set XGBoost settings (see tune.py for the search)
XGB_PARAMS = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 10, "reg_lambda": 5, "pos_weight": "balanced"}


def mono_xgb(cols, y, depth=None, params=None):
    """Monotone-constrained XGBoost. params overrides XGB_PARAMS; pos_weight: "balanced" (negatives / positives),
    "sqrt" (its square root) or "none"."""
    p = {**XGB_PARAMS, **(params or {})}
    if depth is not None:
        p["max_depth"] = depth
    balance = (y == 0).sum() / max(y.sum(), 1)
    spw = {"balanced": balance, "sqrt": np.sqrt(balance), "none": 1.0}[p.pop("pos_weight")]
    cons = tuple(-1 if c in NEG else (1 if c in POS else 0) for c in cols)
    return xgb.XGBClassifier(**p, scale_pos_weight=spw, monotone_constraints=cons, random_state=0, n_jobs=4)
