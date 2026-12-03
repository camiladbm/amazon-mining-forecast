# Forecasting New Gold Mining Across the Amazon

Can free public data predict **where new gold mining will appear next year** anywhere in the Amazon, so that
monitoring and enforcement look in the right places first?

Gold mining spreads across nine Amazon countries, bringing deforestation, mercury pollution and conflict on
indigenous land. This repository divides the area mapped by [Amazon Mining Watch](https://amazonminingwatch.org)
into a 5 km grid and trains a model that ranks every cell by its risk of new mining in the following year.

- **Area:** 9 countries, 329,480 cells of 5 km × 5 km (about 8.2 million km²)
- **Period:** feature years 2019–2024, predicting new mining in 2020–2025 (1,976,880 cell-years)
- **Model:** XGBoost with 19 features built only from public data: past mining, how mining is spreading,
  and rivers
- **Test:** each year is predicted by a model trained only on earlier years

## Main findings

1. **Mining spreads from mining.** 97% of the cells that get new mining lie within 10 km of existing mining.
   Even in cells never mined before, 76% of new mining is within 10 km (median distance 4.5 km).
2. **The model beats the common-sense rule in every country.** "Rank cells by distance to the nearest mining"
   scores PR-AUC 0.62; the model scores **0.75**.
3. **Near existing mining, it beats "it happened here last year".** Within 10 km of mining, the model reaches
   PR-AUC 0.77 against 0.72 for last year's new mining, a gain of +0.048 (95% CI +0.045 to +0.052).
4. **Where no mining has ever been, prediction is hard but far better than chance.** On never-mined cells the
   model scores 0.106, against 0.072 for distance and 0.001 for random guessing.
5. **One model for the whole basin works better than one per country.** Models trained on a single country are
   never clearly better than the basin model, and score lower in most countries (for example Venezuela 0.65
   against 0.70, Ecuador 0.58 against 0.67, Peru 0.87 against 0.90, XGBoost on all cells).

## Results

PR-AUC, averaged over five test years (feature years 2020–2024, so new mining in 2021–2025). PR-AUC measures
how often the cells ranked highest really get new mining, across all list lengths: 1 is perfect and random
guessing scores the share of cells that get mined. 95% intervals come from a bootstrap over cells.

### Whole basin

| Setting | Random guessing | Simple rule | **XGBoost** |
| --- | --- | --- | --- |
| All cells | 0.010 | 0.619 (distance) | **0.747** (0.740–0.756) |
| Within 10 km of existing mining | 0.169 | 0.722 (last year's new mining) | **0.771** (0.761–0.779) |
| Never-mined cells | 0.001 | 0.072 (distance) | **0.106** (0.099–0.120) |

### By country

The basin model (trained on all countries together), scored in each country.

| Country | New-mining cells | All cells: distance | All cells: **XGBoost** | Never-mined: distance | Never-mined: **XGBoost** |
| --- | --- | --- | --- | --- | --- |
| **Whole basin** | 16,380 | 0.62 | **0.75** ✓ | 0.07 | **0.11** ✓ |
| Brazil | 8,141 | 0.57 | **0.70** ✓ | 0.08 | **0.11** ✓ |
| Guyana | 2,902 | 0.67 | **0.77** ✓ | 0.10 | **0.13** ✓ |
| Suriname | 1,693 | 0.78 | **0.87** ✓ | 0.12 | **0.16** |
| Venezuela | 1,330 | 0.57 | **0.70** ✓ | 0.06 | **0.09** ✓ |
| Peru | 1,208 | 0.82 | **0.90** ✓ | 0.17 | **0.21** |
| French Guiana | 580 | 0.44 | **0.61** ✓ | 0.07 | **0.09** |
| Ecuador | 265 | 0.64 | **0.67** | 0.20 | **0.21** |
| Bolivia | 245 | 0.49 | **0.62** ✓ | 0.02 | **0.03** ✓ |
| Colombia | 15 | 0.56 | **0.67** | too few (6) | — |

✓ = XGBoost beats distance in at least 95% of bootstrap draws.

### Within 10 km of existing mining

Models trained only on cells within 10 km of mining, against last year's new mining (the strongest simple rule).

| Country | Distance | Last year's new mining | **XGBoost** | Gain (95% CI) |
| --- | --- | --- | --- | --- |
| **Whole basin** | 0.634 | 0.722 | **0.771** | +0.048 (+0.045 to +0.052) |
| Brazil | 0.591 | 0.687 | **0.731** | +0.044 (+0.038 to +0.050) |
| Guyana | 0.671 | 0.730 | **0.777** | +0.047 (+0.036 to +0.055) |
| Venezuela | 0.587 | 0.651 | **0.734** | +0.083 (+0.070 to +0.093) |
| Suriname | 0.786 | 0.852 | **0.875** | +0.023 (+0.017 to +0.031) |
| Peru | 0.824 | 0.879 | **0.907** | +0.028 (+0.021 to +0.035) |
| French Guiana | 0.438 | 0.583 | **0.622** | +0.038 (+0.018 to +0.062) |
| Ecuador | 0.685 | 0.652 | **0.732** | +0.080 (+0.057 to +0.115) |
| Bolivia | 0.555 | 0.650 | **0.721** | +0.071 (+0.043 to +0.104) |

Full tables, including logistic regression and models trained on one country only, are in
[results/](results/). In the data, French Guiana appears as "France".

## Features

All features for year t use only mining detected up to the end of year t. Arrows show the monotone constraint
in XGBoost (↑ = higher value means more risk, ↓ = lower value means more risk).

| Group | Features |
| --- | --- |
| Past mining (4) | `mining_present` ↑, `new_mining_t` ↑, `new_mining_within_10km_t` ↑, `dist_nearest_mining_km` ↓ |
| Mining dynamics (6) | `dist_recent_mining_km` ↓, `mined_0_5km` ↑, `mined_5_10km` ↑, `mined_10_20km` ↑, `new_within_10km_lag1` ↑, `growth_20km_2yr` |
| River network (5) | `river_net_dist_mining_km` ↓, `dist_downstream_of_mining_km` ↓, `dist_upstream_of_mining_km` ↓, `river_net_dist_recent_km` ↓, `cell_to_reach_km` |
| Rivers (3) | `dist_river_10cms_km` ↓, `dist_river_km`, `dist_river_100cms_km` |
| Interaction (1) | `near_mining_x_river` ↑ (close to mining × close to a river with ≥ 10 m³/s flow) |

## Method

- **Unit:** a 5 km × 5 km cell in year t. **Label:** 1 if new mining is first detected in the cell in year t+1.
- **Grid:** cell centers inside the Amazon Mining Watch coverage area (South America Albers Equal Area);
  each cell gets the country its center falls in (Natural Earth borders).
- **Evaluation:** rolling origin. For each t = 2020–2024, train on all years before t and test on t.
  PR-AUC is computed per test year and averaged. New mining is rare (about 1% of cell-years), so PR-AUC is
  the main metric.
- **Uncertainty:** bootstrap over cells (all years of a cell kept together), 100 draws.
- **Models:** XGBoost (300 trees, depth 3, monotone constraints, class weighting) and, for comparison,
  logistic regression on log-transformed, standardized features.
- **Baselines:** distance to the nearest mining; and, near existing mining, last year's new mining in the
  cell and within 10 km, then distance.

## How to reproduce

Requires Python 3.11+ (results verified with Python 3.13) and about 1 GB of disk space. Run every command from
the repository root. `requirements.txt` pins exact versions; XGBoost results can shift in the third decimal
with other versions.

```bash
pip install -r requirements.txt

python src/download_data.py         # 1. public data into data/raw/ (~0.5 GB)
python src/build_grid_dataset.py    # 2. 5 km grid, labels, past-mining features (~1 min)
python src/add_river_features.py    # 3. distances to rivers
python src/add_dynamic_features.py  # 4. river-network and mining-dynamics features (~1 min)
python src/evaluate.py              # 5. ring statistics, rolling and ring evaluation (~10 min)
```

## Repository structure

```
src/
  config.py                 grid, years and file paths
  download_data.py          step 1: data downloads
  build_grid_dataset.py     step 2: grid, labels, past-mining features
  add_river_features.py     step 3: distances to rivers
  add_dynamic_features.py   step 4: river-network and mining-dynamics features
  models.py                 feature lists, logistic regression and XGBoost definitions
  evaluate.py               step 5: evaluation
results/                    result tables (CSV)
data/                       created by the scripts; not tracked in git
```

## Data sources

| Source | Use | License / terms |
| --- | --- | --- |
| [Amazon Mining Watch](https://source.coop/earthgenome/amazon-mining-watch) (Earth Genome, Pulitzer Center) | Mining detections (labels and features) | CC-BY-4.0 |
| [mining-detector boundaries](https://github.com/earthrise-media/mining-detector) | Study area | See repository |
| [Natural Earth](https://www.naturalearthdata.com) 1:10m countries v5.1.2 | Country of each cell | Public domain |
| [HydroRIVERS](https://hydrosheds.org/page/hydrorivers) v1.0 | Rivers and river network | Free for scientific, educational and commercial use |

## Limitations

- **Labels come from a satellite model.** They include legal mining and some false positives, and miss mining
  the detector cannot see. The model predicts where mining will be *detected*.
- **2025 labels are provisional** (not yet confirmed by Amazon Mining Watch).
- **Colombia** has very few detections (53 in all years), which suggests a gap in detector coverage; it is too
  small to evaluate.
- **Brazil's detections drop sharply in 2024** (4,595 against 8,000–11,000 in earlier years). This may be
  real, for example after enforcement on Yanomami lands from 2023, or may come from a change in the detector.
- **Skill on never-mined cells is low in absolute terms.** A PR-AUC around 0.1 means most of the highest-ranked
  never-mined cells still get no new mining the following year.
- **Hyperparameters were set by hand**, not tuned.

This work grew out of an earlier Peru-only study:
[camiladbm/peru-mining-forecast](https://github.com/camiladbm/peru-mining-forecast).
