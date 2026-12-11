# What Explains Disaster Damage and Federal Funding Across U.S. Counties?

This project uses NOAA, FEMA, Census, and BEA data from 2010–2022 to explore disaster damage and federal funding across U.S. counties.

The project uses machine learning to answer four questions:

1. Which counties have similar disaster patterns?
2. What best predicts high damage: hazard, region, or local economics?
3. How much damage occurs, and how much FEMA funding follows?
4. Which disasters have unusually high damage?

Models were also tested on unseen counties and future years.

## Main Findings

| Analysis | Result |
|---|---|
| Best classification model | LightGBM (AUC: 0.811) |
| Best predictor group | Hazard (AUC: 0.763) |
| Unseen counties | AUC: 0.790 |
| Future years (2019–2022) | AUC: 0.793 |
| Improvement from tuning | +0.0015 AUC |
| Damage regression | R²: 0.328 |
| FEMA funding regression | R²: 0.260 |
| Outliers found | 338 |
| County clusters | 3 |

## Data Sources

| Source | Data |
|---|---|
| [NOAA](https://www.ncei.noaa.gov/stormevents/) | Damage and disaster severity |
| [FEMA](https://www.fema.gov/about/openfema) | Declarations and funding |
| [Census ACS](https://www.census.gov/data/developers/data-sets/acs-5year.html) | County economics |
| [BEA](https://www.bea.gov/data/prices-inflation/regional-price-parities-state-and-metro-area) | Cost of living |

**Study period:** 2010–2022

**Final dataset:** 75,910 records across 3,127 counties.

## Project Structure

```text
config.py                      Project settings
modeling_utils.py              Shared model functions
00_download_data.py            Download data
01_prepare_data.py              Clean data
02_build_warehouse.py           Combine data
03_clustering.py                Group counties
04_classification.py            Predict damage levels
05_regression.py                 Predict damage and funding
06_outlier_detection.py         Find unusual disasters
07_tuning_and_validation.py     Tune and test models
data/                           Raw and processed data
outputs/                        Figures and tables
```

## How to Run

**1. Install packages** (Python 3.9+)

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn scipy requests
```

**2. Download data**

```bash
python 00_download_data.py
```

Download the BEA state-level CSV manually and save it as `data/raw/bea_rpp_state.csv`.

**3. Prepare data**

```bash
python 01_prepare_data.py
python 02_build_warehouse.py
```

**4. Run the models**

```bash
python 03_clustering.py
python 04_classification.py
python 05_regression.py
python 06_outlier_detection.py
python 07_tuning_and_validation.py
```

Set `QUICK = True` in the validation script for a faster run. Run scripts from the folder containing `config.py`.

## Outputs

| Folder/File | Contents |
|---|---|
| `outputs/figures/` | Charts and plots |
| `outputs/tables/` | Results and comparisons |
| `data/processed/` | Cleaned data and county clusters |

## Limitations

- Results show relationships, not cause and effect.
- Some wildfire and earthquake damage values use FEMA project costs as estimates.
- NOAA events without county locations were excluded.
- Economic data comes from the 2019 ACS.
- County clusters have some overlap.

## Reproducibility

The random seed is set to 42. Results may vary slightly across package versions.

## Authors

Kendrian Sanders, Georgia State Univeristy