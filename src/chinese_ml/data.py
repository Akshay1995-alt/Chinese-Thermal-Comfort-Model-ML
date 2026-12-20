"""Loading and harmonising the three Chinese Thermal Comfort Dataset quality-class files."""

import re

import numpy as np
import pandas as pd

from .config import COLUMN_MAP, RAW_DIR, RAW_FILES

MISSING_TOKENS = ["NA", " NA", "NA ", "NA  "]


def _ascii_name(name: str) -> str:
    return re.sub(r"[^\x00-\x7f]", "?", name).strip()


def _age_to_numeric(value) -> float:
    """Numeric age; age ranges such as '18-30' become their mid-point (paper Section 3.2.1)."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
    if not nums:
        return np.nan
    if len(nums) >= 2 and "-" in text:
        return (nums[0] + nums[1]) / 2
    return nums[0]


def _clean_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def load_raw() -> pd.DataFrame:
    """Read the three class files (GBK encoded), unify names and attach the quality label."""
    frames = []
    for quality, filename in RAW_FILES.items():
        df = pd.read_csv(RAW_DIR / filename, encoding="gbk", na_values=MISSING_TOKENS, low_memory=False)
        df.columns = [_ascii_name(c) for c in df.columns]
        df = df.rename(columns=COLUMN_MAP)
        df["quality_class"] = quality
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Fix typos / whitespace, convert age ranges and flag rows whose MRT is not independently measured."""
    df = data.copy()
    for col in ["contributor", "season", "city", "climate_zone", "building_type", "gender", "coolingsys"]:
        df[col] = _clean_text(df[col])

    df["city"] = df["city"].str.replace(r"\s*,\s*", ",", regex=True)
    df["building_type"] = df["building_type"].replace({"Educationnal": "Educational"})
    df["climate_zone"] = df["climate_zone"].replace({"Sever cold zone": "Severe cold zone"})
    df["age_raw"] = df["age"]
    df["age"] = df["age"].map(_age_to_numeric)

    numeric_cols = [
        "height_cm", "weight_kg", "thermal_sensation", "thermal_comfort", "thermal_acceptability",
        "clothing_insulation", "metabolic_rate", "ta", "rh", "vel", "tg", "to",
        "mean_radiant_temperature", "pmv_ce", "ppd_ce",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # MRT is only "measured" when it comes from an independent globe reading. Where the globe
    # temperature is absent or just a copy of Ta, MRT collapses onto Ta (the paper's MRT -> Ta fallback).
    same_as_ta = (df["mean_radiant_temperature"] - df["ta"]).abs() < 1e-6
    globe_not_independent = df["tg"].isna() | ((df["tg"] - df["ta"]).abs() < 1e-6)
    df["mrt_fallback"] = (same_as_ta & globe_not_independent).astype(int)
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


if __name__ == "__main__":
    frame = load_clean()
    print(frame.shape)
    print(frame.groupby("quality_class")["mrt_fallback"].agg(["size", "mean"]))
