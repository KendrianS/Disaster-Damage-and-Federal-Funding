"""
config.py  
Every other script imports from this file, so any choice you want to change
(study years, ACS year, thresholds, random seed, folder names) is changed HERE
once instead of hunting through six scripts.
"""
from pathlib import Path

# Folders (created automatically the first time they are needed)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # untouched downloads
INTERIM_DIR = ROOT / "data" / "interim"    # cleaned, one file per source
PROCESSED_DIR = ROOT / "data" / "processed"  # warehouse + final modelling table
FIG_DIR = ROOT / "outputs" / "figures"     # every plot saved here
TABLE_DIR = ROOT / "outputs" / "tables"    # every results table saved here
for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 2010, 2022   # Years included in the project
ACS_YEAR = 2019                     # Year of county economic data
DOLLAR_YEAR = 2022                  # Adjust all dollars to 2022 values
RANDOM_SEED = 42                    # Keeps results consistent
HIGH_DAMAGE_QUANTILE = 0.75         # Top 25% counts as high damage
OUTLIER_CONTAMINATION = 0.01        # Flag the top 1% unusual events
MIN_RECORDS_PER_HAZARD = 300        # Minimum records needed for outlier detection

# Inflation: CPI-U annual averages (BLS, 1982-84 = 100).
CPI_U = {2010: 218.056, 2011: 224.939, 2012: 229.594, 2013: 232.957,
         2014: 236.736, 2015: 237.017, 2016: 240.007, 2017: 245.120,
         2018: 251.107, 2019: 255.657, 2020: 258.811, 2021: 270.970,
         2022: 292.655}

# Regions: U.S. Census Bureau's 4 regions, keyed by 2-digit state FIPS code

_REGIONS = {
    "Northeast": ["09", "23", "25", "33", "44", "50", "34", "36", "42"],
    "Midwest":   ["17", "18", "26", "39", "55", "19", "20", "27", "29", "31", "38", "46"],
    "South":     ["10", "11", "12", "13", "24", "37", "45", "51", "54", "01",
                  "21", "28", "47", "05", "22", "40", "48"],
    "West":      ["04", "08", "16", "30", "32", "35", "49", "56", "02", "06",
                  "15", "41", "53"],
}
STATE_FIPS_TO_REGION = {f: r for r, fips in _REGIONS.items() for f in fips}

HAZARD_KEYWORDS = [
    ("hurricane", "Hurricane/Tropical"), ("tropical", "Hurricane/Tropical"),
    ("typhoon", "Hurricane/Tropical"), ("storm surge", "Hurricane/Tropical"),
    ("coastal storm", "Hurricane/Tropical"),
    ("flood", "Flood"), ("dam", "Flood"), ("levee", "Flood"), ("tsunami", "Flood"),
    ("tornado", "Tornado"), ("funnel", "Tornado"),
    ("thunderstorm", "Severe Storm"), ("hail", "Severe Storm"),
    ("lightning", "Severe Storm"), ("high wind", "Severe Storm"),
    ("strong wind", "Severe Storm"), ("severe storm", "Severe Storm"),
    ("straight-line", "Severe Storm"), ("wind", "Severe Storm"),
    ("blizzard", "Winter/Cold"), ("snow", "Winter/Cold"), ("ice", "Winter/Cold"),
    ("winter", "Winter/Cold"), ("cold", "Winter/Cold"), ("freez", "Winter/Cold"),
    ("frost", "Winter/Cold"), ("sleet", "Winter/Cold"),
    ("wildfire", "Wildfire"), ("fire", "Wildfire"),
    ("earthquake", "Earthquake"),
    ("heat", "Heat/Drought"), ("drought", "Heat/Drought"),
]
OTHER_HAZARD = "Other"

FEMA_PROXY_HAZARDS = ["Wildfire", "Earthquake"]


def map_hazard(text):
    """Turn any raw disaster name (NOAA or FEMA) into one shared hazard group."""
    t = str(text).lower()
    for keyword, group in HAZARD_KEYWORDS:
        if keyword in t:
            return group
    return OTHER_HAZARD

def save_fig(fig, name):
    """Save a matplotlib figure into outputs/figures and close it."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  saved figure -> {path.relative_to(ROOT)}")
