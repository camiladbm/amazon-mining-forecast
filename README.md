# Forecasting New Gold Mining Across the Amazon

Can free public data predict **where new gold mining will appear next year** anywhere in the Amazon, so that
monitoring and enforcement look in the right places first?

Gold mining spreads across nine Amazon countries, bringing deforestation, mercury pollution and conflict on
indigenous land. This repository divides the area mapped by [Amazon Mining Watch](https://amazonminingwatch.org)
into a 5 km grid, ranks every cell by its risk of new mining in the following year, and tests the ranking on
years the model has not seen.

- **Area:** 9 countries, 329,480 cells of 5 km × 5 km (about 8.2 million km²)
- **Data:** satellite-detected mining from 2018 to September 2026
- **Model:** XGBoost with 19 features built only from public data: past mining, how mining is spreading, and rivers
- **Tests:** a rolling evaluation (2020–2024: each year predicted by a model trained only on earlier years) and a
  held-out year (2026) that was not used for any modelling choice

![Forecast map for 2027](results/forecast_2027_map.png)

## Main findings

1. **Most new mining is existing mining expanding.** 89% of the cells that get new mining already had mining.
   97% lie within 10 km of existing mining.
2. **The model beats the best simple rule, but by a modest margin.** The strongest simple rule is "rank cells by
   last year's new mining" (PR-AUC 0.706). The model reaches **0.747**, a gain of **+0.042** (95% CI +0.037 to
   +0.046), and the gain holds in every country with enough data. Against plain distance to mining (0.619) the gain
   is larger, but distance is the weaker baseline.
3. **The result holds on a year the model never saw.** Ranking cells from their 2025 features and checking against
   new mining detected in 2026, the model scores 0.705 against 0.649 for last year's new mining and 0.527 for
   distance. The 1% of cells it ranks highest contain 68% of the new mining.
4. **New ground is hard to predict.** On cells never mined before, the model scores 0.106 against 0.072 for
   distance (and 0.001 for random guessing). That is far better than chance, but most of the highest-ranked
   never-mined cells still get no new mining the following year.
5. **About 470 cells inside indigenous territories are expected to see new mining in 2027, about 240 of them in
   officially recognised territories.** Calibrated, the model's scores give expected counts; checked year by year,
   they were within −15% to +39% of the actual number inside indigenous territories (held-out 2026: 461 expected,
   405 detected by September).
6. **A simple ring is a strong filter for new ground.** The 10 km ring around existing mining covers 3.9% of
   never-mined land but contains 76% of the new mining on never-mined land.

## Results

PR-AUC measures how often the cells ranked highest really get new mining, across all list lengths: 1 is perfect,
and random guessing scores the share of cells that get new mining. In the rolling evaluation it is averaged over
the five test years (feature years 2020–2024, so new mining in 2021–2025).

**Uncertainty.** 95% intervals come from a block bootstrap: 50 km × 50 km blocks of cells are resampled together,
because neighbouring cells are strongly correlated. With only five test years, the yearly spread is shown as
well.

### Whole basin (rolling evaluation, 2020–2024)

| Setting | Random | Distance | Last year's new mining | **XGBoost** (95% CI) | XGBoost, lowest–highest year |
| --- | --- | --- | --- | --- | --- |
| All cells | 0.010 | 0.619 | 0.706 | **0.747** (0.726–0.772) | 0.673–0.791 |
| Within 10 km of existing mining¹ | 0.169 | 0.634 | 0.722 | **0.771** (0.751–0.789) | 0.705–0.818 |
| Never-mined cells | 0.001 | 0.072 | 0.062 | **0.106** (0.094–0.122) | 0.070–0.122 |

¹ Models trained only on cells within 10 km of mining. Gain over last year's new mining: +0.048 (+0.044 to +0.052).

"Last year's new mining" ranks cells by new mining in the cell in year t, then new mining within 10 km, then
distance. It is the strongest simple rule on all cells; on never-mined cells (which by definition had no mining
last year) distance is stronger.

### By country (rolling evaluation)

The basin model (trained on all countries together), scored in each country. Each part is compared with the
stronger simple rule for that setting.

| Country | New-mining cells | All cells: last year's new mining | All cells: **XGBoost** | Never-mined: distance | Never-mined: **XGBoost** |
| --- | --- | --- | --- | --- | --- |
| **Whole basin** | 16,380 | 0.71 | **0.75** ✓ | 0.07 | **0.11** ✓ |
| Brazil | 8,141 | 0.67 | **0.70** ✓ | 0.08 | **0.11** ✓ |
| Guyana | 2,902 | 0.73 | **0.77** ✓ | 0.10 | **0.13** ✓ |
| Suriname | 1,693 | 0.85 | **0.87** ✓ | 0.12 | **0.16** ✓ |
| Venezuela | 1,330 | 0.63 | **0.70** ✓ | 0.06 | **0.09** ✓ |
| Peru | 1,208 | 0.87 | **0.90** ✓ | 0.17 | **0.21** |
| French Guiana | 580 | 0.58 | **0.61** ✓ | 0.07 | **0.09** |
| Ecuador | 265 | 0.61 | **0.67** ✓ | 0.20 | **0.21** |
| Bolivia | 245 | 0.57 | **0.62** ✓ | 0.02 | **0.03** |
| Colombia | 15 | 0.62 | **0.67** | too few (6) | — |

✓ = XGBoost beats the simple rule in at least 95% of block-bootstrap draws. In the data, French Guiana appears
as "France".

### Held-out year: forecasting 2026

Trained on feature years 2019–2024, then applied once to the 2025 features and scored against new mining
detected in 2026 (3,129 cells). 2026 was not used for any modelling choice. Like a real forecast made at the end
of 2025, the 2025 features use Amazon Mining Watch's provisional (not yet confirmed) 2025 detections.

| Setting | Random | Distance | Last year's new mining | **XGBoost** (95% CI) |
| --- | --- | --- | --- | --- |
| All cells | 0.009 | 0.527 | 0.649 | **0.705** (0.668–0.741) |
| Never-mined cells | 0.001 | 0.046 | 0.048 | **0.067** (0.051–0.091) |

XGBoost beats both rules in every bootstrap draw, basin-wide, on all cells and on never-mined cells. By country
(all cells), it beats last year's new mining significantly in Brazil, Guyana, Suriname, Venezuela, Peru and
French Guiana; in Bolivia and Ecuador (51 and 35 new-mining cells) the difference is not significant. For a team
that can only check a few places: the 1% of cells ranked highest (3,295 cells) contain 68% of the new mining in
2026, against 64% for last year's new mining and 57% for distance.

Scores are lower than in the rolling evaluation. Possible reasons: 2026 covers January–September only, and both
the 2025 features and the 2026 labels are provisional, single-sighting detections, which are noisier than
confirmed ones. Full table, by country: [results/holdout_2026.csv](results/holdout_2026.csv).

### Does the partial last year matter?

The 2027 forecast uses 2026 detections up to September only, while every training year is complete. To measure
what a missing last quarter costs, the held-out test was repeated with the 2025 features rebuilt from
January–September 2025 detections only (11,357 of 13,176):

| 2025 features from | All cells | Never-mined cells |
| --- | --- | --- |
| Full year | 0.705 | 0.067 |
| January–September only | 0.699 | 0.066 |

Losing the last quarter costs about 0.006 PR-AUC, so a forecast made in October is almost as good as one made in
January. Table: [results/partial_year_check.csv](results/partial_year_check.csv).

### Case study: Madre de Dios, Peru

![Madre de Dios: forecast for 2026 vs what happened](results/case_study_madre_de_dios.png)

The held-out forecast made from 2025 data, next to the new mining detected in 2026 in the Madre de Dios mining
corridor (1,615 cells). Of the 237 cells the model placed in the basin-wide top 1%, 175 (74%) had new mining in
2026; those 175 are 88% of the 199 cells with new mining in the area, and all 199 were in the basin-wide top 5%.
Almost all of this is expansion of active mining: only 6 of the 199 cells had never been mined before.
Table: [results/case_study_madre_de_dios.csv](results/case_study_madre_de_dios.csv).

### Forecast for 2027

Trained on feature years 2019–2025 and applied to the 2026 features (detections up to September 2026). The risk
score ranks cells; it is not a calibrated probability.

- **All cells** (map at the top): [results/forecast_2027_top5pct.csv](results/forecast_2027_top5pct.csv) lists
  the 5% highest-risk cells with rank, country and coordinates. The top 1% (3,294 cells) are all cells that
  already have mining: the highest risk is expansion of active sites. The top 1% is concentrated in Brazil (1,613
  cells), Guyana (667), Suriname (353), Peru (271) and Venezuela (223).
- **Where mining could appear for the first time:** the same model, ranking never-mined cells only.
  [results/forecast_2027_never_mined_top1pct.csv](results/forecast_2027_never_mined_top1pct.csv) lists the top 1%
  (3,220 cells; median 3.7 km from existing mining). By country: Brazil 1,776, Guyana 459, Venezuela 337,
  Peru 184, French Guiana 161, Suriname 144, Bolivia 92, Ecuador 51, Colombia 12. Expect lower accuracy here: on
  2026, the model scored 0.067 on never-mined cells (0.046 for distance).

![Where gold mining could appear for the first time in 2027](results/forecast_2027_never_mined_map.png)

### How much: expected new mining in 2027, including inside indigenous territories

The model's scores rank cells but are not probabilities. Calibrated on out-of-sample predictions from 2020–2024
(Platt scaling), they become probabilities, and their sum is an expected number of cells with new mining.
Overlaid on [RAISG](https://www.raisg.org)'s map of indigenous territories (2018; no data for Suriname), this
gives an expected count inside those territories, split by legal status:

- **Recognised:** titled, registered, approved, created, decreed or demarcated.
- **Not yet recognised:** requested, identified, declared but not approved, under self-demarcation, or without
  recognition or demarcation.
- **Status not recorded:** Guyana's territories carry no status in RAISG 2018.

**The method, checked against what happened** (cells with new mining; each year predicted without its own data):

| New mining in | All cells: expected / actual | Recognised territories: expected / actual | Not yet recognised: expected / actual |
| --- | --- | --- | --- |
| 2021 | 3,118 / 3,542 | 253 / 324 | 161 / 162 |
| 2022 | 3,380 / 3,621 | 307 / 359 | 173 / 213 |
| 2023 | 3,480 / 3,533 | 325 / 290 | 204 / 216 |
| 2024 | 3,603 / 2,816 | 308 / 196 | 224 / 175 |
| 2025 | 2,848 / 2,868 | 226 / 208 | 174 / 182 |
| 2026 (held out; Jan–Sep only) | 2,949 / 3,129 | 248 / 199 | 186 / 174 |

The worst miss, 2024, is the year Brazil's detections fell sharply, a change no model built on past mining could
foresee. Over all indigenous territories the errors range from −15% to +39%.

**Correcting for the partial year.** The 2027 forecast uses 2026 detections up to September, while calibration
uses complete years, so the count comes out too low. Rebuilding the same situation for 2025 (inputs from
January–September 2025 vs the full year, same model and calibration) shows by how much: the full-year expected
count is 5.4% higher for all cells, 5.2% inside indigenous territories (3–6% by status)
([results/partial_year_count_check.csv](results/partial_year_count_check.csv)). The 2027 counts below are scaled
up by these ratios. This assumes October–December 2026 adds about as much as October–December 2025 did (14% of
that year's detections).

**2027, corrected for the partial year:**

| Where | Expected cells with new mining | Realistic range¹ |
| --- | --- | --- |
| Whole basin | 3,360 | 2,630–3,820 |
| Inside indigenous territories | 468 | 340–550 |
| — recognised territories | 243 | 155–310 |
| — not yet recognised | 191 | 150–240 |
| — status not recorded (Guyana) | 34 | 26–44 |

¹ The corrected count divided by one plus the largest and smallest past errors for that group.

The not-yet-recognised count is dominated by one area: 155 of its 191 cells fall in a single undemarcated
"indigenous traditional-use area" in southern Venezuela (6,271 cells, without a name in RAISG). In recognised
territories, most expected new mining is in Brazil (147 cells), Peru (43) and Venezuela (24). The recognised
territories with the most:

| Territory | Country | Status (RAISG) | Expected cells with new mining, 2027¹ | Cells already mined by 2026 |
| --- | --- | --- | --- | --- |
| Kayapó | Brazil | Registered | 44 | 116 |
| Yanomami | Brazil | Registered | 23 | 133 |
| Ikabaru | Venezuela | Demarcated | 23 | 57 |
| Munduruku | Brazil | Registered | 18 | 90 |
| Aripuanã | Brazil | Registered | 12 | 28 |
| Sararé | Brazil | Registered | 11 | 17 |

¹ Before the partial-year correction (about +5%).

Full tables: [results/expected_counts_2027.csv](results/expected_counts_2027.csv) (by country, raw and corrected),
[results/expected_2027_territories.csv](results/expected_2027_territories.csv),
[results/expected_counts_check.csv](results/expected_counts_check.csv).

These are counts of 5 km cells whose center lies inside a territory, not areas. Rules for mining inside
indigenous territories differ by country (Brazilian law does not allow it in indigenous lands, for example, while in
Peru it can be authorized on native community land), so the counts say where mining is expected, not whether it is
legal. The model never sees territory boundaries: the overlay counts where its forecast falls, and does not test
whether being a territory changes the risk. Protected areas are not included yet: RAISG shares that layer only
with registered users; once its shapefile is placed in `data/raw/raisg_protected_areas/`, `expected_counts.py`
adds protected areas and the combined count automatically.

### Tuning the settings

The XGBoost settings were set by hand. To check whether that costs accuracy, 30 random settings were compared with
them in a nested evaluation: for each test year, the setting is chosen on the two years before it only, and
2026 is scored once with a setting chosen on 2023–2024
([src/tune.py](src/tune.py), [results/tuning_summary.txt](results/tuning_summary.txt)).

| Feature year (new mining in) | Hand-set: all cells | Tuned: all cells | Hand-set: never-mined | Tuned: never-mined |
| --- | --- | --- | --- | --- |
| 2021 (2022) | 0.784 | 0.794 | 0.122 | 0.130 |
| 2022 (2023) | 0.759 | 0.763 | 0.115 | 0.121 |
| 2023 (2024) | 0.729 | 0.730 | 0.113 | 0.122 |
| 2024 (2025) | 0.673 | 0.676 | 0.070 | 0.071 |
| 2025 (2026, held out) | 0.705 | 0.709 | 0.068 | 0.071 |

Tuning adds +0.0046 on all cells (mean over feature years 2021–2024) and +0.0035 on 2026. The rule fixed before
the search was to switch only for a gain of at least +0.005; +0.0046 falls short, so the hand-set settings stay.
The choice of settings does matter: across the 31 settings, mean validation PR-AUC ranged from 0.688 to 0.753, so
a poor choice would cost about 0.06. The hand-set settings rank 14th of 31, within 0.006 of the best.

### How much of this is optimistic?

The 2020–2024 results were used to choose the features (forest loss, terrain, concessions and longer mining history
were tested and dropped) and the settings, so the model's 2020–2024 scores may be slightly flattering. The simple
rules involve no choices, and 2026 was not used for any. The drop from 2020–2024 to 2026 suggests the effect is
small: both simple rules lost more than the model did.

| | 2020–2024 | 2026 | Change |
| --- | --- | --- | --- |
| Distance | 0.619 | 0.527 | −0.092 |
| Last year's new mining | 0.706 | 0.649 | −0.057 |
| XGBoost | 0.747 | 0.705 | −0.042 |

2026 is the cleanest test; it is one year, so this is evidence, not proof.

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
- **Grid:** cell centers inside the Amazon Mining Watch coverage area (South America Albers Equal Area); each cell
  gets the country its center falls in (Natural Earth borders).
- **Rolling evaluation:** for each t = 2020–2024, train on all years before t and test on t. PR-AUC is computed per
  test year and averaged. New mining is rare (about 1% of cell-years), so PR-AUC is the main metric.
- **Held-out year:** features 2025 → new mining in 2026, scored once.
- **Uncertainty:** block bootstrap (50 km blocks, all years of a cell together), 100 draws (200 for the held-out
  year); lowest and highest test year.
- **Models:** XGBoost (300 trees, depth 3, monotone constraints, class weighting) and, for comparison, logistic
  regression on log-transformed, standardized features. Models trained on one country only are also in
  [results/rolling_results.csv](results/rolling_results.csv); they are never clearly better than the basin model.

## How to reproduce

Requires Python 3.11+ (results verified with Python 3.13) and about 1 GB of disk space. Run every command from the
repository root. `requirements.txt` pins exact versions; XGBoost results can shift in the third decimal with other
versions.

```bash
pip install -r requirements.txt

python src/download_data.py         # 1. public data into data/raw/ (~0.5 GB), checked against pinned checksums
python src/build_grid_dataset.py    # 2. 5 km grid, labels, past-mining features (~1 min)
python src/add_river_features.py    # 3. distances to rivers
python src/add_dynamic_features.py  # 4. river-network and mining-dynamics features (~1 min)
python src/evaluate.py              # 5. ring statistics, rolling and ring evaluation (~10 min)
python src/forecast.py              # 6. held-out 2026 test, partial-year check, case study, 2027 forecast (~6 min)
python src/expected_counts.py       # 7. calibrated expected counts, inside indigenous territories (~3 min)
python src/tune.py                  # 8. optional: settings search with nested evaluation (~30 min)
```

**Pinned data.** The results were produced with files downloaded on 2026-12-01. The Amazon Mining Watch file is
served from a live URL and changes as detections are added and confirmed, so `download_data.py` checks each file's
SHA-256 checksum and stops if it differs. Run it with `--accept-new-data` to continue with newer data; the results
will then differ.

## Repository structure

```
src/
  config.py                 grid, years and file paths
  download_data.py          step 1: data downloads and checksum check
  build_grid_dataset.py     step 2: grid, labels, past-mining features
  add_river_features.py     step 3: distances to rivers
  add_dynamic_features.py   step 4: river-network and mining-dynamics features
  models.py                 feature lists, simple rules, logistic regression and XGBoost definitions
  evaluate.py               step 5: rolling evaluation
  forecast.py               step 6: held-out year, partial-year check, case study, forecast and maps
  expected_counts.py        step 7: calibrated expected counts, overall and inside indigenous territories
  tune.py                   step 8: settings search with nested evaluation
results/                    result tables (CSV), forecast lists and maps
data/                       created by the scripts; not tracked in git
```

## Data sources

| Source | Use | License / terms |
| --- | --- | --- |
| [Amazon Mining Watch](https://source.coop/earthgenome/amazon-mining-watch) (Earth Genome, Pulitzer Center) | Mining detections (labels and features) | CC-BY-4.0 |
| [mining-detector boundaries](https://github.com/earthrise-media/mining-detector) | Study area | See repository |
| [Natural Earth](https://www.naturalearthdata.com) 1:10m countries v5.1.2 | Country of each cell, map borders | Public domain |
| [HydroRIVERS](https://hydrosheds.org/page/hydrorivers) v1.0 | Rivers and river network | Free for scientific, educational and commercial use |
| [RAISG](https://www.raisg.org) indigenous territories 2018 (via [WRI's ArcGIS mirror](https://gis.wri.org/server/rest/services/Amazon_Mining)) | Overlay for expected counts | [RAISG use licence](https://www.raisg.org/en/terms-of-use/); cite "RAISG, Red Amazónica de Información Socioambiental Georreferenciada" |

## Limitations

- **Labels come from a satellite model.** They include legal mining and some false positives, and miss mining the
  detector cannot see. The model predicts where mining will be *detected*.
- **Confirmation uses the following year.** Amazon Mining Watch confirms a detection when it is seen again the next
  year, and the file keeps only confirmed detections up to 2024. So in the rolling evaluation, the features for year
  t use detections that were only confirmed in t+1, slightly cleaner than what was known at the end of t. The
  held-out test avoids this: its features use the provisional detections available at the time.
- **Recent labels are provisional.** New mining in 2025 and 2026 comes from single sightings, not yet confirmed,
  and 2026 covers January–September only (the partial-year check above suggests this costs little).
- **Intervals may still be optimistic.** Blocks of 50 km reduce, but may not remove, spatial correlation, and there
  are only five test years.
- **Colombia** has very few detections (53 in all years), which suggests a gap in detector coverage; it is too small
  to evaluate.
- **Brazil's detections drop sharply in 2024** (4,595 against 8,000–11,000 in earlier years). This may be real, for
  example after enforcement on Yanomami lands from 2023, or may come from a change in the detector.
- **Choices were made on the 2020–2024 results** (features and settings), so those scores may be slightly
  optimistic; see "How much of this is optimistic?" above. 2026 is the cleaner test.

This work grew out of an earlier Peru-only study:
[camiladbm/peru-mining-forecast](https://github.com/camiladbm/peru-mining-forecast).
