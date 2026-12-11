"""
  * NOAA Storm Events "details" files, one per year   (damage outcome)
  * OpenFEMA Disaster Declarations                     (declaration info)
  * OpenFEMA Public Assistance Funded Projects Details (federal funding)
  * Census ACS 5-year county table                     (income, home value, ...)
  https://www.bea.gov/data/prices-inflation/regional-price-parities-state-and-metro-area
"""
import re
import requests
import pandas as pd
from config import RAW_DIR, START_YEAR, END_YEAR, ACS_YEAR

NOAA_INDEX = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
FEMA_DECLARATIONS = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries.csv"
FEMA_PA = "https://www.fema.gov/api/open/v1/PublicAssistanceFundedProjectsDetails.csv"
ACS_VARIABLES = {
    "B19013_001E": "median_income",      # median household income
    "B25077_001E": "median_home_value",  # median value of owner-occupied homes
    "B01003_001E": "population",         # total population
    "B17001_001E": "poverty_universe",   # people for whom poverty is determined
    "B17001_002E": "poverty_count",      # people below the poverty line
}


def download(url, dest):
    if dest.exists():
        print(f"  already have {dest.name}, skipping")
        return
    print(f"  downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def get_noaa():
    html = requests.get(NOAA_INDEX, timeout=60).text
    for year in range(START_YEAR, END_YEAR + 1):
        pattern = rf"StormEvents_details-ftp_v1\.0_d{year}_c\d+\.csv\.gz"
        match = re.search(pattern, html)
        if match is None:
            print(f"  !! no NOAA details file found for {year}")
            continue
        download(NOAA_INDEX + match.group(0), RAW_DIR / f"noaa_details_{year}.csv.gz")

CENSUS_API_KEY = "bfb8248ee6d351ae1a3e891af76bda8f26d0d99d"
def get_acs():
    dest = RAW_DIR / f"acs_{ACS_YEAR}_county.csv"
    if dest.exists():
        print(f"  already have {dest.name}, skipping")
        return
    url = (f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
           f"?get=NAME,{','.join(ACS_VARIABLES)}&for=county:*"
           f"&key={CENSUS_API_KEY}")
    rows = requests.get(url, timeout=120).json()
    df = pd.DataFrame(rows[1:], columns=rows[0]).rename(columns=ACS_VARIABLES)
    df.to_csv(dest, index=False)
    print(f"  saved {dest.name} ({len(df)} counties)")


if __name__ == "__main__":
    print("NOAA Storm Events"); get_noaa()
    print("OpenFEMA declarations"); download(FEMA_DECLARATIONS, RAW_DIR / "fema_declarations.csv")
    print("OpenFEMA public assistance projects"); download(FEMA_PA, RAW_DIR / "fema_pa_projects.csv")
    print("Census ACS"); get_acs()
    print("\nReminder: add the BEA file by hand -> data/raw/bea_rpp_state.csv")
