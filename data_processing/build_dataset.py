"""
MS&E 226 project -- build ONE tract-level dataset for California (2020 census tracts).

One row = one California census tract, identified by its 11-digit GEOID.
Outcome: has_dcfc = 1 if the tract contains >= 1 open, public DC fast charging station (AFDC).

This script only ASSEMBLES the data. On purpose, it does NOT:
  - drop any tract (zero-population tracts and duplicate GEOIDs are only counted and reported),
  - impute, transform or scale anything (missing values stay as NaN),
  - split the data into development / holdout sets.
Do those next, in this order: remove duplicates -> 80/20 split -> explore and preprocess on dev only.

Setup:
  pip install geopandas pyogrio openpyxl requests
  export NREL_API_KEY=...        # required the first time (AFDC download)
  export CENSUS_API_KEY=...      # required the first time (ACS download)
  python data_processing/build_dataset.py

Output:
  data/processed/ca_tracts_dataset.csv
  data/processed/build_log.json   (dates, row counts, join diagnostics, package versions)
"""
from __future__ import annotations   # lets "tuple[...]" type hints work on Python 3.8

import json
import os
import sys
from datetime import date
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import requests


# =====================================================================================
# BLOCK 0 - Configuration: where the files are, which columns to read, API settings
# =====================================================================================
CRS_METERS = 3310          # California Albers projection, in meters: used for every distance

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"

FILES = {
    "ces": RAW / "calenviroscreen50.csv",                  # .csv or .xlsx
    "dac": RAW / "sb535_dac_2026.csv",                     # .csv or .xlsx
    "tracts": RAW / "tl_2024_06_tract.zip",
    "cenpop": RAW / "CenPop2020_Mean_TR06.txt",
    "roads": RAW / "tl_2024_us_primaryroads.zip",
    "substations": RAW / "osm_substations_ca.geojson",     # optional: manual Overpass Turbo export
    "osm_cache": RAW / "osm_substations_ca.json",          # created on first run if no export above
    "ruca": RAW / "RUCA-codes-2020-tract.csv",
    "acs_cache": RAW / "acs5_2020_2024_ca_tracts.csv",     # created on first run
    "afdc_cache": RAW / "afdc_ca_dcfc_public_open.csv",    # created on first run
}

# CalEnviroScreen 5.0 column names (5.0 uses short names; checked against calenviroscreen50.csv).
# If one is wrong, the script stops and lists the real columns.
# Raw indicator values only -- no percentiles, no composite CES score.
CES_COLS = {
    "geoid": "tract",
    "county_name": "county",
    "region": "region",
    "diesel_pm": "diesel",
    "pm25": "pm",
    "traffic": "traffic",
    "education": "edu",
}

# Column holding the tract ID in the 2026 DAC file (tribal-area rows are ignored automatically).
DAC_GEOID_COL = "tract"
DAC_SHEET = 0

# ACS 2020-2024 5-year (latest release as of Oct 2026): table variable -> our column name.
ACS_YEAR = 2024
ACS_VARS = {
    "B01003_001E": "acs_pop",
    "B19013_001E": "median_hh_income",
    "B25001_001E": "housing_units",
    "B25003_001E": "occ_units",
    "B25003_003E": "renter_units",
    "B25024_001E": "units_in_structure_total",
    "B25024_002E": "units_sf_detached",
    "B25044_001E": "hh_vehicle_total",
    "B25044_003E": "owner_no_vehicle",
    "B25044_010E": "renter_no_vehicle",
}

# AFDC request: open (status E), public, DC fast, California only.
AFDC_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.csv"   # NREL became NLR (old nrel.gov host is gone)
AFDC_PARAMS = {
    "fuel_type": "ELEC",
    "state": "CA",
    "status": "E",                 # E = available (excludes planned P and temporarily unavailable T)
    "access": "public",
    "ev_charging_level": "dc_fast",
    "limit": "all",
}

# Substations come from OpenStreetMap (the public CEC/HIFLD layers are no longer open).
# The script sends OSM_QUERY itself, trying the servers below in order (a busy server answers 502/504).
# You can also run the query on https://overpass-turbo.eu/ and save Export -> GeoJSON as FILES["substations"].
OVERPASS_SERVERS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
OSM_QUERY = """
[out:json][timeout:300];
area["ISO3166-2"="US-CA"][admin_level=4]->.ca;
nwr["power"="substation"]["substation"!~"traction|minor_distribution"](area.ca);
out center;
"""


# =====================================================================================
# BLOCK 1 - Small helper functions used by every loader
# =====================================================================================
def to_geoid(s: pd.Series) -> pd.Series:
    """Turn any tract ID into an 11-digit string (CES stores it as a 10-digit number, DAC as "6001400900.000...")."""
    s = s.astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)
    return s.str.zfill(11)


def read_table(path: Path, **kw) -> pd.DataFrame:
    """Read a CSV or Excel file; stop with a clear message if the file is missing."""
    if not path.exists():
        sys.exit(f"Missing input file: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, **kw)
    return pd.read_csv(path, **{k: v for k, v in kw.items() if k != "sheet_name"})


def require_cols(df: pd.DataFrame, cols, source: str):
    """Stop and print the real column names if an expected column is not in the file."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"[{source}] columns not found: {missing}\nAvailable columns:\n{list(df.columns)}")


def safe_ratio(num, den):
    """num / den, with NaN instead of an error or infinity when den is 0 or missing."""
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    return np.where(den > 0, num / den, np.nan)


def one_row_per_geoid(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """For a table we JOIN onto CES: keep one row per GEOID, otherwise the join would copy CES rows.
    This does not remove observations from the dataset; it only protects the merge."""
    n_dup = int(df["GEOID"].duplicated().sum())
    if n_dup:
        print(f"  [{source}] {n_dup} repeated GEOIDs in this source -> first one kept for the join")
        df = df.drop_duplicates("GEOID")
    return df


# =====================================================================================
# BLOCK 2 - CalEnviroScreen 5.0: the base table (one row per tract) + pollution/education/region
# =====================================================================================
def load_ces() -> pd.DataFrame:
    df = read_table(FILES["ces"], dtype={CES_COLS["geoid"]: str})
    require_cols(df, CES_COLS.values(), "CalEnviroScreen")
    df = df[list(CES_COLS.values())].rename(columns={v: k for k, v in CES_COLS.items()})
    df["GEOID"] = to_geoid(df.pop("geoid"))
    for c in ["diesel_pm", "pm25", "traffic", "education"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")   # CES missing-value codes become NaN
    return df


# =====================================================================================
# BLOCK 3 - SB 535 disadvantaged community flag (2026 designation)
# =====================================================================================
def load_dac() -> pd.DataFrame:
    df = read_table(FILES["dac"], sheet_name=DAC_SHEET, dtype={DAC_GEOID_COL: str})
    require_cols(df, [DAC_GEOID_COL], "DAC 2026")
    ids = to_geoid(df[DAC_GEOID_COL].dropna())
    ids = ids[ids.str.fullmatch(r"06\d{9}")]           # keep California tract IDs, drop tribal-area rows
    return pd.DataFrame({"GEOID": ids.unique(), "sb535_dac": 1})


# =====================================================================================
# BLOCK 4 - ACS 2020-2024: income, tenure, housing type, vehicles (downloaded once, then cached)
# =====================================================================================
def load_acs() -> pd.DataFrame:
    cache = FILES["acs_cache"]
    if not cache.exists():
        key = os.environ.get("CENSUS_API_KEY")
        if not key:   # the API now redirects keyless requests to a "Missing Key" page
            sys.exit("Set CENSUS_API_KEY (free key: https://api.census.gov/data/key_signup.html)")
        print("  downloading ACS from api.census.gov ...")
        params = {"get": ",".join(ACS_VARS), "for": "tract:*", "in": "state:06", "key": key}
        r = requests.get(f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5", params=params, timeout=120)
        r.raise_for_status()
        if "json" not in r.headers.get("Content-Type", ""):
            sys.exit(f"Census API did not return data (invalid key?). Final URL: {r.url}")
        rows = r.json()
        pd.DataFrame(rows[1:], columns=rows[0]).to_csv(cache, index=False)
    df = pd.read_csv(cache, dtype={"state": str, "county": str, "tract": str})
    df["GEOID"] = df["state"].str.zfill(2) + df["county"].str.zfill(3) + df["tract"].str.zfill(6)
    df = df.rename(columns=ACS_VARS)
    for c in ACS_VARS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan                   # Census codes like -666666666 mean "not available"
    out = pd.DataFrame({"GEOID": df["GEOID"]})
    out["acs_pop"] = df["acs_pop"]
    out["housing_units"] = df["housing_units"]
    out["median_hh_income"] = df["median_hh_income"]
    out["renter_share"] = safe_ratio(df["renter_units"], df["occ_units"])
    out["sf_detached_share"] = safe_ratio(df["units_sf_detached"], df["units_in_structure_total"])
    out["zero_vehicle_share"] = safe_ratio(df["owner_no_vehicle"] + df["renter_no_vehicle"],
                                           df["hh_vehicle_total"])
    return one_row_per_geoid(out, "ACS")


# =====================================================================================
# BLOCK 5 - Tract polygons (TIGER 2024): shapes for the spatial joins + land area for densities
# =====================================================================================
def load_tracts() -> gpd.GeoDataFrame:
    if not FILES["tracts"].exists():
        sys.exit(f"Missing input file: {FILES['tracts']}")
    g = gpd.read_file(FILES["tracts"], columns=["GEOID", "ALAND"], engine="pyogrio")
    g["GEOID"] = to_geoid(g["GEOID"])
    g["land_km2"] = pd.to_numeric(g["ALAND"], errors="coerce") / 1e6   # ALAND is in square meters
    return one_row_per_geoid(g[["GEOID", "land_km2", "geometry"]], "TIGER tracts")


# =====================================================================================
# BLOCK 6 - One point per tract: the 2020 population center (where distances start from)
# =====================================================================================
def tract_points(tracts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cp = pd.read_csv(FILES["cenpop"], dtype=str, encoding="utf-8-sig")
    cp["GEOID"] = cp["STATEFP"].str.zfill(2) + cp["COUNTYFP"].str.zfill(3) + cp["TRACTCE"].str.zfill(6)
    pts = gpd.GeoDataFrame(
        cp[["GEOID"]],
        geometry=gpd.points_from_xy(cp["LONGITUDE"].astype(float), cp["LATITUDE"].astype(float)),
        crs=4269,
    ).to_crs(CRS_METERS)
    # Tracts missing from the file (e.g. no residents): use a point inside the polygon instead.
    fallback = tracts.to_crs(CRS_METERS)[["GEOID", "geometry"]].copy()
    fallback["geometry"] = fallback.geometry.representative_point()
    fallback = fallback[~fallback["GEOID"].isin(pts["GEOID"])]
    if len(fallback):
        print(f"  {len(fallback)} tracts without a population center -> point inside the polygon")
    pts = pd.concat([pts, fallback], ignore_index=True)
    return gpd.GeoDataFrame(pts, geometry="geometry", crs=CRS_METERS)


def nearest_distance_km(points: gpd.GeoDataFrame, features: gpd.GeoDataFrame, name: str) -> pd.DataFrame:
    """For each tract point, distance (km) to the closest feature (road, substation, ...)."""
    j = gpd.sjoin_nearest(points[["GEOID", "geometry"]], features[["geometry"]], distance_col="d_m")
    out = j.groupby("GEOID", as_index=False)["d_m"].min()   # ties can create duplicate rows
    out[name] = out.pop("d_m") / 1000.0
    return out


# =====================================================================================
# BLOCK 7 - Distance to the nearest major highway (TIGER primary roads)
# =====================================================================================
def highway_distance(points: gpd.GeoDataFrame, tracts: gpd.GeoDataFrame) -> pd.DataFrame:
    roads = gpd.read_file(FILES["roads"], engine="pyogrio")
    minx, miny, maxx, maxy = tracts.to_crs(roads.crs).total_bounds
    roads = roads.cx[minx - 1: maxx + 1, miny - 1: maxy + 1]   # California + ~100 km (neighbor states)
    roads = roads.to_crs(CRS_METERS)
    return nearest_distance_km(points, roads, "dist_highway_km")


# =====================================================================================
# BLOCK 8 - Distance to the nearest substation (OpenStreetMap)
# =====================================================================================
def download_osm_substations() -> dict:
    """Send OSM_QUERY to each Overpass server until one answers; keep the raw answer in data/raw/."""
    for server in OVERPASS_SERVERS:
        try:
            print(f"  asking {server} ...")
            r = requests.post(server, data={"data": OSM_QUERY}, timeout=400,
                              headers={"User-Agent": "MS&E226 student project (Stanford)"})
            r.raise_for_status()
            result = r.json()
            FILES["osm_cache"].write_text(json.dumps(result))
            return result
        except (requests.RequestException, ValueError) as e:
            print(f"    failed ({e.__class__.__name__}: {str(e)[:80]}) -> next server")
    sys.exit("All Overpass servers failed. Wait a few minutes and rerun, or use the manual export.")


def load_substations() -> gpd.GeoDataFrame:
    """One point per substation, with its OSM tags 'power' and 'substation'."""
    if FILES["substations"].exists():                      # manual Overpass Turbo export
        return gpd.read_file(FILES["substations"], engine="pyogrio")
    if FILES["osm_cache"].exists():                        # answer saved by a previous run
        result = json.loads(FILES["osm_cache"].read_text())
    else:
        result = download_osm_substations()
    rows = []
    for el in result.get("elements", []):
        # Nodes carry lat/lon directly; ways and relations carry a 'center' (because of 'out center').
        loc = el if "lat" in el else el.get("center")
        if not loc:
            continue
        tags = el.get("tags", {})
        rows.append({"osm_id": f"{el['type']}/{el['id']}", "power": tags.get("power"),
                     "substation": tags.get("substation"), "lon": loc["lon"], "lat": loc["lat"]})
    df = pd.DataFrame(rows)
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=4326)


def substation_distance(points: gpd.GeoDataFrame) -> pd.DataFrame:
    subs = load_substations()
    if "substation" in subs.columns:          # re-apply the query's tag filter, just in case
        print("  substation types:", subs["substation"].value_counts(dropna=False).head(8).to_dict())
        subs = subs[~subs["substation"].astype(str).str.contains("traction|minor_distribution", regex=True)]
    if "power" in subs.columns:
        subs = subs[subs["power"] == "substation"]   # keeps built substations only
    subs = subs.to_crs(CRS_METERS)
    subs = subs[subs.geometry.notna() & ~subs.geometry.is_empty]
    subs["geometry"] = subs.geometry.representative_point()   # substation outline -> one point
    print(f"  {len(subs)} substations kept")
    return nearest_distance_km(points, subs, "dist_substation_km")


# =====================================================================================
# BLOCK 9 - Urban / suburban / rural class (USDA RUCA 2020)
# =====================================================================================
def load_ruca() -> pd.DataFrame:
    df = pd.read_csv(FILES["ruca"], dtype={"TractFIPS20": str}, encoding="latin-1")   # file has "Doña Ana" etc.
    require_cols(df, ["TractFIPS20", "PrimaryRUCA"], "RUCA")
    df["GEOID"] = to_geoid(df["TractFIPS20"])
    df = df[df["GEOID"].str.startswith("06")]                   # California only
    code = pd.to_numeric(df["PrimaryRUCA"], errors="coerce")
    # Fixed mapping chosen in advance: 1 metro core; 2-3 metro commuting; 4-10 micro/small town/rural.
    df["urban_class"] = np.select([code == 1, code.isin([2, 3]), code.between(4, 10)],
                                  ["urban", "suburban", "rural"], default=None)
    df["ruca_primary"] = code.where(code != 99)                 # 99 = water tract, no code
    return one_row_per_geoid(df[["GEOID", "ruca_primary", "urban_class"]], "RUCA")


# =====================================================================================
# BLOCK 10 - The outcome: open public DC fast chargers (AFDC), counted per tract
# =====================================================================================
def load_stations() -> pd.DataFrame:
    cache = FILES["afdc_cache"]
    if not cache.exists():
        key = os.environ.get("NREL_API_KEY")
        if not key:
            sys.exit("Set NREL_API_KEY (free key) or place the AFDC CSV at " + str(cache))
        print("  downloading AFDC stations ...")
        r = requests.get(AFDC_URL, params={**AFDC_PARAMS, "api_key": key}, timeout=300)
        r.raise_for_status()
        cache.write_bytes(r.content)
    st = pd.read_csv(cache, low_memory=False, encoding="utf-8-sig")
    require_cols(st, ["Status Code", "Access Code", "EV DC Fast Count", "Latitude", "Longitude", "ID"], "AFDC")
    # Re-apply the filters, whatever way the file was downloaded.
    st = st[(st["Status Code"] == "E")
            & (st["Access Code"].astype(str).str.lower() == "public")
            & (pd.to_numeric(st["EV DC Fast Count"], errors="coerce") > 0)
            & st["Latitude"].notna() & st["Longitude"].notna()]
    return st.drop_duplicates("ID")                  # a station listed twice counts once


def outcome_by_tract(stations: pd.DataFrame, tracts: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    pts = gpd.GeoDataFrame(stations[["ID"]],
                           geometry=gpd.points_from_xy(stations["Longitude"], stations["Latitude"]),
                           crs=4326).to_crs(CRS_METERS)
    polys = tracts.to_crs(CRS_METERS)[["GEOID", "geometry"]]
    # Which tract polygon contains each station?
    inside = gpd.sjoin(pts, polys, predicate="within", how="left").drop_duplicates("ID")
    # Stations geocoded just offshore (piers, harbors): attach to the nearest tract if within 500 m.
    unmatched = inside[inside["GEOID"].isna()][["ID", "geometry"]]
    snapped = gpd.sjoin_nearest(unmatched, polys, max_distance=500, how="left").drop_duplicates("ID")
    matched = pd.concat([inside[inside["GEOID"].notna()][["ID", "GEOID"]],
                         snapped[snapped["GEOID"].notna()][["ID", "GEOID"]]])
    counts = matched.groupby("GEOID").size().rename("n_dcfc").reset_index()
    diag = {"stations_kept": int(len(stations)),
            "stations_snapped_500m": int(snapped["GEOID"].notna().sum()),
            "stations_unassigned": int(snapped["GEOID"].isna().sum())}
    return counts, diag


# =====================================================================================
# BLOCK 11 - Main: load everything, join on GEOID, build row-wise features, save one file
# =====================================================================================
def main():
    log = {"build_date": str(date.today()), "acs_release": f"{ACS_YEAR - 4}-{ACS_YEAR} 5-year",
           "versions": {"pandas": pd.__version__, "geopandas": gpd.__version__, "numpy": np.__version__}}

    # 11a. Load every source.
    print("Loading sources ...")
    ces = load_ces()
    tracts = load_tracts()
    acs = load_acs()
    dac = load_dac()
    ruca = load_ruca()
    pts = tract_points(tracts)
    hwy = highway_distance(pts, tracts)
    sub = substation_distance(pts)
    if FILES["osm_cache"].exists():           # date of the OSM data, for the report
        log["osm_data_timestamp"] = json.loads(FILES["osm_cache"].read_text()).get("osm3s", {}).get("timestamp_osm_base")
    counts, diag = outcome_by_tract(load_stations(), tracts)
    log["afdc"] = {**diag, "file": str(FILES["afdc_cache"])}

    # 11b. Left-join each source onto the CES tract list and report tracts that found no match.
    print("Joining on GEOID ...")
    df = ces.copy()
    for name, part in [("TIGER tracts", tracts.drop(columns="geometry")), ("ACS", acs),
                       ("RUCA", ruca), ("highway", hwy), ("substations", sub)]:
        missing = int((~df["GEOID"].isin(part["GEOID"])).sum())
        print(f"  {name:<13} CES tracts with no match: {missing}")
        log.setdefault("join_no_match", {})[name] = missing
        df = df.merge(part, on="GEOID", how="left")
    df = df.merge(dac, on="GEOID", how="left")
    df["sb535_dac"] = df["sb535_dac"].fillna(0).astype(int)    # not on the DAC list = 0 (not missing)

    # 11c. Outcome: 1 if at least one station, 0 otherwise. The count itself is dropped (it is the outcome).
    df = df.merge(counts, on="GEOID", how="left")
    df["has_dcfc"] = (df["n_dcfc"].fillna(0) > 0).astype(int)
    df = df.drop(columns="n_dcfc")

    # 11d. Row-wise derived columns (each uses only that tract's own values: nothing is fitted).
    df["pop_density_km2"] = safe_ratio(df["acs_pop"], df["land_km2"])
    df["housing_density_km2"] = safe_ratio(df["housing_units"], df["land_km2"])
    df["county_fips"] = df["GEOID"].str[:5]                    # grouping ID (e.g. county CV), not a feature

    # 11e. Report only -- nothing is dropped here.
    log["n_zero_population_tracts"] = int((df["acs_pop"].fillna(0) == 0).sum())
    log["n_duplicate_geoids"] = int(df["GEOID"].duplicated().sum())
    print(f"  zero-population tracts (kept): {log['n_zero_population_tracts']}")
    print(f"  duplicate GEOIDs (kept):       {log['n_duplicate_geoids']}")

    # 11f. Order the columns and save.
    cols = ["GEOID", "county_fips", "county_name", "has_dcfc",
            "pop_density_km2", "diesel_pm", "pm25", "traffic", "median_hh_income", "education",
            "sb535_dac", "zero_vehicle_share", "renter_share", "sf_detached_share", "housing_density_km2",
            "dist_highway_km", "dist_substation_km", "urban_class", "region",
            "acs_pop", "housing_units", "land_km2", "ruca_primary"]
    df = df[cols].reset_index(drop=True)
    log["n_rows"] = int(len(df))

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ca_tracts_dataset.csv", index=False)
    with open(OUT / "build_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nDone: {len(df)} rows x {len(cols)} columns -> {OUT / 'ca_tracts_dataset.csv'}")


if __name__ == "__main__":
    main()
