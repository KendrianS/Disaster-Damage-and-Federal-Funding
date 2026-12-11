"""
02_build_warehouse.py  --  DATA WAREHOUSE 
Joins the cleaned sources into ONE analysis table and stores it in a small
SQLite database laid out as a star schema:

    dim_county   one row per county   (ACS economics, region, cost of living)
    dim_hazard   one row per hazard group
    fact_disaster one row per county x year x hazard  (damage + funding)

Unit of analysis ("one disaster record") = a county, in a year, hit by one hazard
group.  NOAA has no FEMA declaration number, so county + year + hazard group is
the link between the two agencies' data.

Output: data/processed/warehouse.db  and  data/processed/master.csv
"""
import sqlite3
import numpy as np
import pandas as pd
from config import (INTERIM_DIR, PROCESSED_DIR, STATE_FIPS_TO_REGION,
                    FEMA_PROXY_HAZARDS, OTHER_HAZARD)

KEYS = ["county_fips", "year", "hazard_group"]

noaa = pd.read_csv(INTERIM_DIR / "noaa_county_year_hazard.csv", dtype={"county_fips": str})
funding = pd.read_csv(INTERIM_DIR / "fema_funding_county_year_hazard.csv", dtype={"county_fips": str})
declared = pd.read_csv(INTERIM_DIR / "fema_declared_county_year_hazard.csv", dtype={"county_fips": str})
acs = pd.read_csv(INTERIM_DIR / "acs_county.csv", dtype={"county_fips": str})
rpp = pd.read_csv(INTERIM_DIR / "bea_rpp_state.csv", dtype={"state_fips": str})


# 1. Fact table: outer-join so a record survives if EITHER agency saw it

fact = (noaa.drop(columns="rpp")
            .merge(funding.drop(columns="rpp"), on=KEYS, how="outer")
            .merge(declared, on=KEYS, how="outer"))
fact = fact[fact["hazard_group"] != OTHER_HAZARD]       # drop biological, terror, etc.

num_fill = ["noaa_damage", "event_count", "casualties", "federal_funding",
            "pa_project_cost", "declarations"]
fact[num_fill] = fact[num_fill].fillna(0)               # "not recorded" = 0 dollars/events
fact["declared"] = (fact["declarations"] > 0).astype(int)

# Damage outcome.  NOAA does not price wildfire / earthquake damage, so for those
# hazards we fall back to FEMA's estimated project cost as a PROXY.  The column
# damage_source records which one was used so later scripts can treat them apart.
use_proxy = fact["hazard_group"].isin(FEMA_PROXY_HAZARDS) & (fact["noaa_damage"] == 0)
fact["damage_total"] = np.where(use_proxy, fact["pa_project_cost"], fact["noaa_damage"])
fact["damage_source"] = np.where(use_proxy, "FEMA_PA_proxy", "NOAA")


# 2. Dimension tables

acs["state_fips"] = acs["county_fips"].str[:2]
acs["region"] = acs["state_fips"].map(STATE_FIPS_TO_REGION)
dim_county = acs.merge(rpp, on="state_fips", how="left")
dim_county = dim_county.dropna(subset=["region"])        # drops territories (PR, etc.)

dim_hazard = pd.DataFrame({"hazard_group": sorted(fact["hazard_group"].unique())})
dim_hazard["damage_is_proxy"] = dim_hazard["hazard_group"].isin(FEMA_PROXY_HAZARDS).astype(int)

# 3. Store in SQLite, then ask SQL for the joined "master" table

db_path = PROCESSED_DIR / "warehouse.db"
with sqlite3.connect(db_path) as con:
    dim_county.to_sql("dim_county", con, if_exists="replace", index=False)
    dim_hazard.to_sql("dim_hazard", con, if_exists="replace", index=False)
    fact.to_sql("fact_disaster", con, if_exists="replace", index=False)
    master = pd.read_sql_query("""
        SELECT f.*, c.county_name, c.state_fips, c.region,
               c.median_income, c.median_home_value, c.population,
               c.poverty_rate, c.rpp
        FROM fact_disaster f
        INNER JOIN dim_county c ON f.county_fips = c.county_fips
    """, con)


# 4. Log-transform the heavily skewed variables (small events vs. mega-disasters
#    differ by factors of millions; log1p tames that and handles zeros)
master["log_damage"] = np.log1p(master["damage_total"])
master["log_funding"] = np.log1p(master["federal_funding"])
master["log_income"] = np.log(master["median_income"])
master["log_home_value"] = np.log(master["median_home_value"])
master["log_population"] = np.log(master["population"])
master["log_casualties"] = np.log1p(master["casualties"])

master.to_csv(PROCESSED_DIR / "master.csv", index=False)

# Quick sanity report

print(f"Warehouse written to {db_path.name}")
print(f"master table: {len(master):,} records, {master['county_fips'].nunique():,} counties, "
      f"years {master['year'].min()}-{master['year'].max()}")
print("\nRecords by hazard group:");  print(master["hazard_group"].value_counts().to_string())
print("\nRecords by region:");        print(master["region"].value_counts().to_string())
print(f"\nShare with damage > 0: {(master['damage_total'] > 0).mean():.1%}   "
      f"with federal funding > 0: {(master['federal_funding'] > 0).mean():.1%}")
print("Missing values in key columns:")
print(master[["median_income", "median_home_value", "poverty_rate", "rpp"]].isna().sum().to_string())
