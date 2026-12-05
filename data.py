"""
SKELETON ONLY: you write every function body.
Module 1: pull, clean, and join the raw data into three tables (A, B, C).
"""
from __future__ import annotations
import pandas as pd
import requests
import os

os.makedirs("data", exist_ok=True)

# Spending uses postal abbreviations; Census and LAUS use state FIPS.
CENSUS_KEY = "7b489b2910a654f1675da93e6cad7484b74951d2"
STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06",
    "CO": "08", "CT": "09", "DE": "10", "FL": "12", "GA": "13",
    "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19",
    "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24",
    "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29",
    "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34",
    "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39",
    "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45",
    "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50",
    "VA": "51", "WA": "53", "WV": "54", "WI": "55", "WY": "56",
}

sector_codes = {
    "31": "Manufacturing",
    "32": "Manufacturing",
    "33": "Manufacturing",
    "54": "Prof., Scientific & Technical",
    "23": "Construction",
    "56": "Admin & Support",
    "51": "Information",
}

USA_SPENDING = "https://api.usaspending.gov/api/v2/"
CENSUS = "https://api.census.gov"
BLS_STATE_LAUS = ("https://api.bls.gov/publicAPI/v2/timeseries/data/")


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(
            ",", "", regex=False), errors="coerce")


def _fy_body(fiscal_year: int) -> dict:
    return {
        "agencies": [{"type": "awarding", "tier": "toptier",
                      "name": "Department of Defense"}],
        "award_type_codes": ["A", "B", "C", "D"],
        "time_period": [{"start_date": f"{fiscal_year - 1}-10-01",
                         "end_date": f"{fiscal_year}-09-30"}],
    }


def fetch_dod_by_state(fiscal_year: int) -> pd.DataFrame:
    """Fetch DoD obligations by place-of-performance state for a year."""
    url = USA_SPENDING + "search/spending_by_geography/"
    body = {"scope": "place_of_performance", "geo_layer": "state",
            "filters": _fy_body(fiscal_year)}
    response = requests.post(url, json=body, timeout=60)
    response.raise_for_status()
    data = response.json()
    results = data.get("results", [])
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(columns=["state_code", "amount"])

    # This endpoint's shape_code is the two-letter postal abbreviation.
    code_col = "shape_code" if "shape_code" in df else "state_code"
    amount_col = "aggregated_amount" if "aggregated_amount" in df else "amount"
    df = df.rename(columns={code_col: "state_code", amount_col: "amount"})
    df["state_code"] = (
        df["state_code"].astype(str).str.strip().str.upper())
    df["amount"] = _numeric(df["amount"])
    # Keep exactly the 50 states. The API may also return DC and territories.
    df = df.loc[df["state_code"].isin(STATE_FIPS), [
        "state_code", "amount"]]
    return df.groupby(
        "state_code",
        as_index=False,
        dropna=False)["amount"].sum()


def fetch_dod_naics(state_code: str, fiscal_year: int) -> pd.DataFrame:
    """Fetch all pages of DoD spending by six-digit NAICS for one state."""
    url = USA_SPENDING + "search/spending_by_category/naics/"
    body = {"filters": _fy_body(fiscal_year) | {
        "place_of_performance_locations": [{
            "country": "USA", "state": state_code.upper()}]
    }, "limit": 100, "page": 1}
    rows = []
    while True:
        response = requests.post(url, json=body, timeout=60)
        response.raise_for_status()
        payload = response.json()
        page_rows = payload.get("results", [])
        rows.extend(page_rows)
        metadata = payload.get("page_metadata") or {}
        has_next = metadata.get("has next")
        if has_next is None:
            total = metadata.get("total", metadata.get("total_pages"))
            has_next = (body["page"] < total) if isinstance(
                total, int) else len(page_rows) == body["limit"]
        if not page_rows or not has_next:
            break
        body["page"] += 1

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["code", "name", "amount"])
    df = df.rename(
        columns={
            "naics": "code",
            "naics_code": "code",
            "naics_description": "name",
            "description": "name"})
    for col in ("code", "name", "amount"):
        if col not in df:
            df[col] = pd.NA
    df["code"] = df["code"].astype(str).str.replace(
        r"\.0$", "", regex=True).str.zfill(6)
    df["amount"] = _numeric(df["amount"])
    df = df[df["code"].str.fullmatch(r"\d{6}", na=False)]
    return df.groupby(["code", "name"], as_index=False,
                      dropna=False)["amount"].sum()


def to_sector(naics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate six-digit NAICS spending into two-digit sectors."""
    df = naics_df.copy()
    df["code"] = df["code"].astype(str).str.replace(
        r"\.0$", "", regex=True).str.zfill(6)
    df["amount"] = _numeric(df["amount"])
    df["sector"] = df["code"].str[:2].map(sector_codes).fillna("Other")
    return df.groupby("sector", as_index=False)["amount"].sum()


def fetch_acs(
        year: int,
        variables: list[str],
        profile: bool = False) -> pd.DataFrame:
    """Fetch ACS five-year state estimates and convert values to numeric."""
    endpoint = (f"/data/{year}/acs/acs5/profile" if profile
                else f"/data/{year}/acs/acs5")
    params = {"get": ",".join(["NAME", *variables]),
              "for": "state:*", "key": CENSUS_KEY}
    response = requests.get(CENSUS + endpoint, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()
    if not data:
        return pd.DataFrame(columns=["NAME", *variables, "state"])
    df = pd.DataFrame(data[1:], columns=data[0])
    for col in variables:
        df[col] = _numeric(df[col])
        # ACS uses negative estimate codes for unavailable or suppressed data.
        df[col] = df[col].mask(df[col] < 0)
    return df


def load_laus() -> pd.DataFrame:
    """Fetch state annual-average unemployment from BLS for 2015 and 2023."""
    series_by_fips = {
        fips: f"LAUST{fips}{'0' * 11}03"
        for fips in STATE_FIPS.values()
    }
    series_ids = list(series_by_fips.values())
    rows = []
    # The public BLS API accepts at most 25 series per unauthenticated request.
    for start in range(0, len(series_ids), 25):
        payload = {
            "seriesid": series_ids[start:start + 25],
            "startyear": "2015",
            "endyear": "2023",
            "annualaverage": True,
        }
        response = requests.post(
            BLS_STATE_LAUS, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        if result.get("status") != "REQUEST_SUCCEEDED":
            raise ValueError(
                "BLS API request failed: "
                f"{'; '.join(result.get('message', []))}")
        for series in result.get("Results", {}).get("series", []):
            fips = series["seriesID"][5:7]
            for observation in series.get("data", []):
                if (observation.get("period") == "M13"
                        and observation.get("year") in {"2015", "2023"}):
                    rows.append({
                        "fips": fips,
                        "year": int(observation["year"]),
                        "unemployment_rate": observation["value"],
                    })
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("BLS API returned no state annual-average data.")
    out["unemployment_rate"] = _numeric(out["unemployment_rate"])
    out = out.drop_duplicates(["fips", "year"]).reset_index(drop=True)
    expected = {(fips, year) for fips in STATE_FIPS.values()
                for year in (2015, 2023)}
    observed = set(zip(out["fips"], out["year"]))
    if observed != expected:
        missing = sorted(expected - observed)
        raise ValueError(
            f"BLS API is missing state/year observations: {missing}")
    return out


def build_table_a() -> pd.DataFrame:
    """FY2023 totals and sector breakdown for the top ten states."""
    totals = fetch_dod_by_state(2023)
    top = totals.nlargest(10, "amount").copy()
    pieces = []
    for state in top["state_code"]:
        sectors = to_sector(fetch_dod_naics(state, 2023))
        sectors["state_code"] = state
        pieces.append(sectors)
    sector_table = pd.concat(
        pieces,
        ignore_index=True) if pieces else pd.DataFrame(
        columns=[
            "sector",
            "amount",
            "state_code"])
    sector_table = sector_table.pivot(
        index="state_code",
        columns="sector",
        values="amount").fillna(0).reset_index()
    sector_table.columns.name = None
    return top.merge(
        sector_table,
        on="state_code",
        how="left").sort_values(
        "amount",
        ascending=False).reset_index(
            drop=True)


def build_table_b() -> pd.DataFrame:
    """Join FY2023 DoD spending with 2023 ACS income and population."""
    dod = fetch_dod_by_state(2023)
    dod["fips"] = dod["state_code"].map(STATE_FIPS)
    acs = fetch_acs(2023, ["B19013_001E", "B01003_001E"])
    education = fetch_acs(2023, ["DP02_0068PE"], profile=True)
    acs = acs.merge(education[["state", "DP02_0068PE"]],
                    on="state", validate="one_to_one")
    acs = acs.rename(
        columns={
            "state": "fips",
            "B19013_001E": "median_household_income",
            "B01003_001E": "population",
            "DP02_0068PE": "bachelors_or_higher_pct"})
    acs["fips"] = acs["fips"].astype(str).str.strip().str.zfill(2)
    acs = acs[acs["fips"].isin(STATE_FIPS.values())]
    merged = dod.merge(acs[["fips",
                            "NAME",
                            "median_household_income",
                            "population",
                            "bachelors_or_higher_pct"]],
                       on="fips",
                       how="outer",
                       indicator=True)
    if not merged["_merge"].eq("both").all():
        unmatched = merged.loc[merged["_merge"] != "both", [
            "state_code", "fips", "NAME", "_merge"]]
        raise ValueError(
            "DoD/ACS state join has unmatched rows:\n"
            f"{unmatched.to_string(index=False)}")
    merged["dod_per_capita"] = merged["amount"] / merged["population"]
    return merged.drop(columns="_merge").sort_values(
        "state_code").reset_index(drop=True)


def build_table_c() -> pd.DataFrame:
    """Compare per-person DoD spending and unemployment across years."""
    spend_frames = []
    for fy in (2015, 2023):
        frame = fetch_dod_by_state(fy)
        frame["fips"] = frame["state_code"].map(STATE_FIPS)
        frame = frame.rename(columns={"amount": f"dod_fy{fy}"})
        spend_frames.append(frame[["fips", f"dod_fy{fy}"]])
    spend = spend_frames[0].merge(
        spend_frames[1],
        on="fips",
        how="outer",
        validate="one_to_one")
    pop_frames = []
    for year in (2015, 2023):
        frame = fetch_acs(year, ["B01003_001E"])
        frame = frame.rename(
            columns={
                "state": "fips",
                "B01003_001E": f"population_{year}"})
        frame["fips"] = frame["fips"].astype(str).str.zfill(2)
        frame = frame[frame["fips"].isin(STATE_FIPS.values())]
        pop_frames.append(frame[["fips", f"population_{year}"]])
    result = spend.merge(
        pop_frames[0],
        on="fips",
        how="outer").merge(
        pop_frames[1],
        on="fips",
        how="outer")
    laus = load_laus().pivot(
        index="fips",
        columns="year",
        values="unemployment_rate").reset_index()
    laus = laus.rename(
        columns={
            2015: "unemployment_rate_2015",
            2023: "unemployment_rate_2023"})
    result = result.merge(laus, on="fips", how="left")
    fips_state = {fips: state for state, fips in STATE_FIPS.items()}
    result["state_code"] = result["fips"].map(fips_state)
    result["dod_pc_2015"] = result["dod_fy2015"] / result["population_2015"]
    result["dod_pc_2023"] = result["dod_fy2023"] / result["population_2023"]
    result["pct_change_pc_spend"] = (
        result["dod_pc_2023"] / result["dod_pc_2015"] - 1) * 100
    result["unemp_change_pp"] = result["unemployment_rate_2023"] - \
        result["unemployment_rate_2015"]
    return result.sort_values("state_code").reset_index(drop=True)


if __name__ == "__main__":
    print(fetch_dod_naics("WA", 2023))
    fetch_dod_by_state(2023)
    print(fetch_acs(2023, ["B19013_001E", "B01003_001E"]).head())
