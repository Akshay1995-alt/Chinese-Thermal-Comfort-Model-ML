"""Project-wide constants: paths, column mapping, feature lists and feature groups."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RAW_FILES = {
    0: "Chinese Thermal Comfort Dataset Class I.csv",
    1: "Chinese Thermal Comfort Dataset Class II.csv",
    2: "Chinese Thermal Comfort Dataset Class III.csv",
}
QUALITY_LABELS = {0: "Class I", 1: "Class II", 2: "Class III"}

SEED = 42

# Raw column (non-ASCII characters replaced by "?") -> unified name (paper Table A.8 naming)
COLUMN_MAP = {
    "ID": "id",
    "A1.Code": "code",
    "A2.Date": "date",
    "A3.Data Contributor": "contributor",
    "A4.Season": "season",
    "A5.City": "city",
    "A6.Climate Zone": "climate_zone",
    "B1.Building Type": "building_type",
    "B2.Building Function": "building_function",
    "B3.Floors": "floors",
    "B4.Building Operation Mode": "coolingsys",
    "B5.Room (Length?Width)": "room_size",
    "B5.Room Height (m)": "room_height",
    "C1.Sex": "gender",
    "C2.Age": "age",
    "C3.Height?cm?": "height_cm",
    "C4.Weight?kg?": "weight_kg",
    "C5.Living Years": "living_years",
    "D1.TSV": "thermal_sensation",
    "D2.TCV": "thermal_comfort",
    "D3.TAV": "thermal_acceptability",
    "D5.Clothing Insulation (clo)": "clothing_insulation",
    "D6.Metabolic Rate (met)": "metabolic_rate",
    "Measured Height (m)": "measured_height",
    "E1.Indoor Air Temperature (?)": "ta",
    "E2.Indoor Relative Humidity (%)": "rh",
    "E3.Indoor Air Velocity (m/s)": "vel",
    "E4.Globe Temperature (?)": "tg",
    "E5.Roof Temperature (?)": "t_roof",
    "E5.Wall Temperature (?)": "t_wall",
    "E5.Floor Temperature (?)": "t_floor",
    "F1.Operative Temperature (?)": "to",
    "F2.Mean Radiant Temperature (?)": "mean_radiant_temperature",
    "F3.Radiant Temperature Asymmetry (?)": "radiant_asymmetry",
    "F4.PMV": "pmv_ce",
    "F5.PPD": "ppd_ce",
    "G1.Real-Time Outdoor Temperature (?)": "ta_out_rt",
    "G2.Mean Daily Outdoor Temperature (?)": "ta_out_daily",
    "G3.Monthly Mean Outdoor Temperature (?)": "ta_out",
    "G4.7-Day Running Mean Outdoor Temperature (?)": "ta_out_7d",
    "G4.15-Day Running Mean Outdoor Temperature (?)": "ta_out_15d",
    "G5.Mean Daily Outdoor Relative Humidity (%)": "rh_out",
    "G6.Mean Daily Outdoor Air Velocity (m/s)": "vel_out",
}

TARGET = "thermal_sensation"

NUMERIC_FEATURES = [
    "mean_radiant_temperature",
    "ta",
    "rh",
    "vel",
    "metabolic_rate",
    "to",
    "clothing_insulation",
    "age",
    "height_cm",
    "weight_kg",
]
CATEGORICAL_FEATURES = [
    "contributor",
    "season",
    "city",
    "climate_zone",
    "building_type",
    "gender",
    "coolingsys",
    "quality_class",
]

# Rule-based defaults (JOS3 defaults quoted in the paper, Section 3.2.1)
DEMOGRAPHIC_DEFAULTS = {"height_cm": 172.0, "weight_kg": 74.43, "age": 20.0, "gender": "Male"}

# Joint-perturbation sets (paper Table 2, restricted to columns present in the Chinese raw data)
FEATURE_GROUPS = {
    "pmvset": ["mean_radiant_temperature", "ta", "vel", "metabolic_rate", "clothing_insulation", "rh"],
    "perset": ["metabolic_rate", "clothing_insulation", "gender", "age", "height_cm", "weight_kg"],
    "perMVt": ["gender", "age", "height_cm", "weight_kg"],
    "airset": ["vel"],
    "taset": ["ta"],
    "radset": ["mean_radiant_temperature", "to"],
    "SYSset": ["coolingsys", "building_type"],
    "locset": ["city"],
    "wetset": ["climate_zone", "season"],
}
