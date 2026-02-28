from __future__ import annotations
from pathlib import Path
import re
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"

# Basic ICD-10 pattern: 1 letter + 2 digits + optional (. + 1-4 alnum)
ICD10_REGEX = re.compile(r"^[A-TV-Z][0-9]{2}(\.[A-Z0-9]{1,4})?$")
# Basic CPT pattern: 5 digits
CPT_REGEX = re.compile(r"^[0-9]{5}$")


def safe_parse_dates(series: pd.Series) -> pd.Series:
    """
    Parse dates robustly:
    - handles 'YYYY-MM-DD' and 'DD-MM-YYYY' and other common variants
    - coerces invalid dates to NaT instead of crashing
    """
    s = series.astype(str).str.strip()

    # Try standard parsing first (YYYY-MM-DD etc.)
    dt1 = pd.to_datetime(s, errors="coerce")

    # For any remaining NaT, try day-first parsing (DD-MM-YYYY etc.)
    mask = dt1.isna()
    if mask.any():
        dt2 = pd.to_datetime(s[mask], errors="coerce", dayfirst=True)
        dt1.loc[mask] = dt2

    return dt1


def load_data():
    patients = pd.read_csv(DATA_DIR / "raw_patients.csv")
    claims = pd.read_csv(DATA_DIR / "raw_claims.csv")
    labs = pd.read_csv(DATA_DIR / "raw_labs.csv")

    # Robust date parsing
    claims["service_date"] = safe_parse_dates(claims["service_date"])
    labs["lab_date"] = safe_parse_dates(labs["lab_date"])

    return patients, claims, labs


def validate_codes(claims: pd.DataFrame) -> pd.DataFrame:
    df = claims.copy()

    df["icd10"] = df["icd10"].astype(str).str.strip()
    df["cpt"] = df["cpt"].astype(str).str.strip()
    df["paid_amount"] = pd.to_numeric(df["paid_amount"], errors="coerce")

    df["icd10_valid"] = df["icd10"].str.match(ICD10_REGEX)
    df["cpt_valid"] = df["cpt"].str.match(CPT_REGEX)
    df["service_date_valid"] = df["service_date"].notna()

    df["code_valid"] = df["icd10_valid"] & df["cpt_valid"] & df["service_date_valid"]
    return df


def hedis_diabetes_hba1c_control(claims: pd.DataFrame, labs: pd.DataFrame) -> dict:
    """
    Toy HEDIS-like metric:
    - Denominator: patients with diabetes ICD-10 E11.9
    - Numerator: those with HbA1c lab result < 8.0
    """
    diabetes_pts = (
        claims.loc[claims["icd10"] == "E11.9", "patient_id"]
        .dropna()
        .unique()
        .tolist()
    )
    denom = len(diabetes_pts)

    hba1c = labs[(labs["lab_name"] == "HbA1c") & (labs["patient_id"].isin(diabetes_pts))].copy()
    hba1c["result_value"] = pd.to_numeric(hba1c["result_value"], errors="coerce")

    controlled_pts = hba1c[hba1c["result_value"] < 8.0]["patient_id"].nunique()
    rate = (controlled_pts / denom) if denom else 0.0

    return {
        "measure": "Diabetes HbA1c Control (<8.0)",
        "denominator": int(denom),
        "numerator": int(controlled_pts),
        "rate": float(rate),
    }


def hedis_bp_screening(claims: pd.DataFrame) -> dict:
    """
    Toy metric:
    - Denominator: all unique patients
    - Numerator: patients with a visit CPT 99213 or 99214 (proxy for screening)
    """
    denom = int(claims["patient_id"].nunique())
    screened = int(claims[claims["cpt"].isin(["99213", "99214"])]["patient_id"].nunique())
    rate = (screened / denom) if denom else 0.0

    return {
        "measure": "BP Screening Proxy (99213/99214)",
        "denominator": denom,
        "numerator": screened,
        "rate": float(rate),
    }


def compute_exec_kpis(patients: pd.DataFrame, claims_validated: pd.DataFrame) -> pd.DataFrame:
    total_claims = int(len(claims_validated))
    valid_claims = int(claims_validated["code_valid"].sum())
    invalid_claims = int(total_claims - valid_claims)

    total_paid = float(claims_validated["paid_amount"].fillna(0).sum())
    avg_paid = float(claims_validated["paid_amount"].mean())

    invalid_date_rows = int(claims_validated["service_date"].isna().sum())
    invalid_icd_rows = int((~claims_validated["icd10_valid"]).sum())
    invalid_cpt_rows = int((~claims_validated["cpt_valid"]).sum())

    return pd.DataFrame(
        [
            ("total_patients", int(patients["patient_id"].nunique())),
            ("total_claims", total_claims),
            ("valid_claims", valid_claims),
            ("invalid_claims", invalid_claims),
            ("invalid_service_date_rows", invalid_date_rows),
            ("invalid_icd10_rows", invalid_icd_rows),
            ("invalid_cpt_rows", invalid_cpt_rows),
            ("total_paid_amount", total_paid),
            ("avg_paid_amount", avg_paid),
        ],
        columns=["metric", "value"],
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    patients, claims, labs = load_data()
    claims_validated = validate_codes(claims)

    # Measures (use validated claims for denominators when possible)
    m1 = hedis_diabetes_hba1c_control(claims_validated[claims_validated["code_valid"]], labs)
    m2 = hedis_bp_screening(claims_validated[claims_validated["code_valid"]])

    measures_df = pd.DataFrame([m1, m2])
    kpis_df = compute_exec_kpis(patients, claims_validated)

    # Save outputs
    claims_validated.to_csv(OUT_DIR / "claims_validated.csv", index=False)
    measures_df.to_csv(OUT_DIR / "hedis_measures.csv", index=False)
    kpis_df.to_csv(OUT_DIR / "exec_kpis.csv", index=False)

    print("✅ Healthcare HEDIS analytics pipeline ran successfully.")
    print("\nExecutive KPIs:")
    print(kpis_df)
    print("\nHEDIS-style Measures:")
    print(measures_df)


if __name__ == "__main__":
    main()