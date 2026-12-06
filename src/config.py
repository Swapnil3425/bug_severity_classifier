from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"
JDT_SUBSET_PATH = PROCESSED_DIR / "jdt_subset.csv"
JDT_FEATURES_PATH = PROCESSED_DIR / "jdt_features.csv"

API_BASE_URL = "https://bugs.eclipse.org/bugs/rest"
DEFAULT_PRODUCT = "JDT"
DEFAULT_MAX_RECORDS = 2000
RANDOM_SEED = 42

REQUIRED_COLUMNS = [
    "bug_id",
    "summary",
    "description",
    "severity",
    "product",
    "component",
    "creation_time",
    "status",
]
VALID_SEVERITIES = {
    "blocker",
    "critical",
    "major",
    "normal",
    "minor",
    "trivial",
    "enhancement",
}
