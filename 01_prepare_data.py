"""
Turns each raw source into a small, clean table keyed the same way, so the next
script can join them. The common key is:

  county_fips (5 digits)  +  year  +  hazard_group
This script cleans and prepares the raw data so all the sources 
can be combined later. It standardizes disaster types, removes 
duplicates, converts damage amounts into numbers, and groups the
 data by county, year, and hazard type. It also adjusts dollar 
 amounts for inflation and cost of living and cleans up the county economic data.
"""
import glob
import numpy as np
import pandas as pd
from config import (RAW_DIR, INTERIM_DIR, START_YEAR, END_YEAR, ACS_YEAR,
                    DOLLAR_YEAR, CPI_U, map_hazard)


# Small helpers
def pick_col(df, *candidates):
    lookup = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise KeyError(f"None of {candidates} found. Columns are: {list(df.columns)}")


def parse_damage(series):
    """NOAA stores damage as text like '10.00K', '1.5M', '2B' or '0'.
    Convert to plain dollars; anything unreadable/missing becomes 0."""
    s = series.astype(str).str.strip().str.upper()
    parts = s.str.extract(r"^([0-9.]+)([KMB]?)$")
    number = pd.to_numeric(parts[0], errors="coerce")
    multiplier = parts[1].map({"K": 1e3, "M": 1e6, "B": 1e9, "": 1.0}).fillna(1.0)
    return (number * multiplier).fillna(0.0)


def make_fips(state_code, county_code):
    """Build a 5-digit county FIPS string, e.g. state 6 + county 37 -> '06037'."""
    st = pd.to_numeric(state_code, errors="coerce").astype("Int64").astype(str).str.zfill(2)
    co = pd.to_numeric(county_code, errors="coerce").astype("Int64").astype(str).str.zfill(3)
    return st + co


def inflation_factor(year_series):
    """Multiplier that converts a year's dollars into DOLLAR_YEAR dollars."""
    return DOLLAR_YEAR_CPI / year_series.map(CPI_U)


DOLLAR_YEAR_CPI = CPI_U[DOLLAR_YEAR]

# BEA regional price parities  (cost-of-living index, 100 = national average)
def load_bea():
    path = RAW_DIR / "bea_rpp_state.csv"
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    # keep only the overall "All items" index (not goods/housing/services)
    desc_col = pick_col(df, "Description")
    df = df[df[desc_col].str.contains("All items", case=False, na=False)]
    fips_col = pick_col(df, "GeoFips", "GeoFIPS")
    df["state_fips"] = df[fips_col].str.replace(r"\D", "", regex=True).str[:2]
    year_cols = [c for c in df.columns if c.isdigit() and START_YEAR <= int(c) <= END_YEAR]
    values = df[year_cols].apply(pd.to_numeric, errors="coerce")
    # RPP barely moves year to year, so use the study-period average per state
    out = pd.DataFrame({"state_fips": df["state_fips"], "rpp": values.mean(axis=1)})
    out = out[out["state_fips"].str.len() == 2].dropna().drop_duplicates("state_fips")
    out = out[out["state_fips"] != "00"]  # drop national row if present
    print(f"  BEA: {len(out)} states with an RPP value")
    return out


def adjust_dollars(df, money_cols, rpp):
    """Convert nominal dollars -> real (DOLLAR_YEAR) dollars -> cost-of-living
    adjusted dollars.  Adds an 'rpp' column so later steps can reuse it."""
    df = df.copy()
    df["state_fips"] = df["county_fips"].str[:2]
    df = df.merge(rpp, on="state_fips", how="left")
    # if a state has no RPP, assume national average (100) rather than lose rows
    df["rpp"] = df["rpp"].fillna(100.0)
    factor = inflation_factor(df["year"]) / (df["rpp"] / 100.0)
    for col in money_cols:
        df[col] = df[col] * factor
    return df.drop(columns="state_fips")

# NOAA Storm Events -> damage outcome
def load_noaa(rpp):
    files = sorted(glob.glob(str(RAW_DIR / "noaa_details_*.csv.gz")))
    if not files:
        raise FileNotFoundError("No NOAA files in data/raw. Run 00_download_data.py first.")
    use = ["EVENT_ID", "YEAR", "STATE_FIPS", "CZ_TYPE", "CZ_FIPS", "EVENT_TYPE",
           "DAMAGE_PROPERTY", "DAMAGE_CROPS", "MAGNITUDE",
           "DEATHS_DIRECT", "INJURIES_DIRECT"]
    raw = pd.concat((pd.read_csv(f, usecols=use, low_memory=False) for f in files),
                    ignore_index=True)
    n_start = len(raw)
    raw = raw.drop_duplicates("EVENT_ID")                      # duplicate events

    # damage in dollars: property + crop
    raw["damage"] = parse_damage(raw["DAMAGE_PROPERTY"]) + parse_damage(raw["DAMAGE_CROPS"])
    raw["casualties"] = raw[["DEATHS_DIRECT", "INJURIES_DIRECT"]].fillna(0).sum(axis=1)

    # NOAA logs many events (winter storms, hurricanes, ...) by forecast ZONE
    # instead of county.  We can only place county events on a county map, so we
    # keep those and REPORT how much we lose (mention this in the paper).
    is_county = raw["CZ_TYPE"].eq("C")
    print(f"  NOAA: {n_start:,} events -> {len(raw):,} after de-duplication")
    print(f"  NOAA: county-level events = {is_county.mean():.1%} of events, "
          f"{raw.loc[is_county, 'damage'].sum() / max(raw['damage'].sum(), 1):.1%} of damage dollars")
    raw = raw[is_county].copy()

    raw["county_fips"] = make_fips(raw["STATE_FIPS"], raw["CZ_FIPS"])
    raw["year"] = raw["YEAR"].astype(int)
    raw["hazard_group"] = raw["EVENT_TYPE"].map(map_hazard)
    raw = raw[raw["year"].between(START_YEAR, END_YEAR)]

    # aggregate: one row per county x year x hazard
    agg = (raw.groupby(["county_fips", "year", "hazard_group"], as_index=False)
              .agg(noaa_damage=("damage", "sum"),
                   event_count=("EVENT_ID", "count"),
                   max_magnitude=("MAGNITUDE", "max"),
                   casualties=("casualties", "sum")))
    agg = adjust_dollars(agg, ["noaa_damage"], rpp)
    print(f"  NOAA: {len(agg):,} county-year-hazard rows")
    return agg

# OpenFEMA declarations -> which counties were federally declared
def load_fema_declarations():
    df = pd.read_csv(RAW_DIR / "fema_declarations.csv", low_memory=False)
    num = pick_col(df, "disasterNumber")
    inc = pick_col(df, "incidentType")
    begin = pick_col(df, "incidentBeginDate")
    st = pick_col(df, "fipsStateCode")
    co = pick_col(df, "fipsCountyCode")
    df["hazard_group"] = df[inc].map(map_hazard)
    df["year"] = pd.to_datetime(df[begin], errors="coerce", utc=True).dt.year

    # one row per disaster -> lookup used to label the funding records
    lookup = (df.sort_values("year").groupby(num, as_index=False)
                .agg(hazard_group=("hazard_group", "first"), year=("year", "min")))
    lookup = lookup.rename(columns={num: "disasterNumber"})

    # county-level designations only (county code 000 means 'statewide')
    county = df[pd.to_numeric(df[co], errors="coerce").fillna(0) > 0].copy()
    county["county_fips"] = make_fips(county[st], county[co])
    declared = (county.groupby(["county_fips", "year", "hazard_group"], as_index=False)
                      .agg(declarations=(num, "nunique")))
    declared = declared[declared["year"].between(START_YEAR, END_YEAR)]
    declared["year"] = declared["year"].astype(int)
    print(f"  FEMA declarations: {len(declared):,} county-year-hazard rows")
    return lookup, declared

# OpenFEMA Public Assistance -> federal funding outcome
def load_fema_funding(lookup, rpp):
    df = pd.read_csv(RAW_DIR / "fema_pa_projects.csv", low_memory=False)
    num = pick_col(df, "disasterNumber")
    st = pick_col(df, "stateNumberCode")
    co = pick_col(df, "countyCode")
    fed = pick_col(df, "federalShareObligated")
    proj = pick_col(df, "projectAmount")
    df = df.drop_duplicates()
    df = df.rename(columns={num: "disasterNumber"})
    df = df[pd.to_numeric(df[co], errors="coerce").fillna(0) > 0].copy()  # drop statewide
    df["county_fips"] = make_fips(df[st], df[co])
    df = df.merge(lookup, on="disasterNumber", how="inner")  # adds hazard_group + year
    df = df[df["year"].between(START_YEAR, END_YEAR)]
    df["year"] = df["year"].astype(int)
    df["federal_funding"] = pd.to_numeric(df[fed], errors="coerce").fillna(0)
    df["pa_project_cost"] = pd.to_numeric(df[proj], errors="coerce").fillna(0)
    agg = (df.groupby(["county_fips", "year", "hazard_group"], as_index=False)
             [["federal_funding", "pa_project_cost"]].sum())
    agg = adjust_dollars(agg, ["federal_funding", "pa_project_cost"], rpp)
    print(f"  FEMA funding: {len(agg):,} county-year-hazard rows")
    return agg

# Census ACS -> local economic and housing conditions
def load_acs():
    df = pd.read_csv(RAW_DIR / f"acs_{ACS_YEAR}_county.csv", dtype={"state": str, "county": str})
    df["county_fips"] = df["state"].str.zfill(2) + df["county"].str.zfill(3)
    for col in ["median_income", "median_home_value", "population",
                "poverty_universe", "poverty_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan      # Census uses -666666666 for 'missing'
    df["poverty_rate"] = df["poverty_count"] / df["poverty_universe"]
    keep = ["county_fips", "NAME", "median_income", "median_home_value",
            "population", "poverty_rate"]
    return df[keep].rename(columns={"NAME": "county_name"})


if __name__ == "__main__":
    print("BEA cost of living");        rpp = load_bea()
    print("NOAA Storm Events");         noaa = load_noaa(rpp)
    print("FEMA declarations");         lookup, declared = load_fema_declarations()
    print("FEMA public assistance");    funding = load_fema_funding(lookup, rpp)
    print("Census ACS");                acs = load_acs()

    rpp.to_csv(INTERIM_DIR / "bea_rpp_state.csv", index=False)
    noaa.to_csv(INTERIM_DIR / "noaa_county_year_hazard.csv", index=False)
    declared.to_csv(INTERIM_DIR / "fema_declared_county_year_hazard.csv", index=False)
    funding.to_csv(INTERIM_DIR / "fema_funding_county_year_hazard.csv", index=False)
    acs.to_csv(INTERIM_DIR / "acs_county.csv", index=False)
    print("\nDone. Cleaned tables written to data/interim/")
