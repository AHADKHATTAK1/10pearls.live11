from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")

@dataclass(frozen=True)
class Settings:
    city: str = os.getenv("CITY", "Islamabad")
    lat: float = float(os.getenv("LAT", "33.6844"))
    lon: float = float(os.getenv("LON", "73.0479"))
    timezone: str = os.getenv("TIMEZONE", "Asia/Karachi")
    drift_data_threshold: float = float(os.getenv("DRIFT_DATA_THRESHOLD", "0.5"))
    drift_model_ratio_threshold: float = float(os.getenv("DRIFT_MODEL_RATIO_THRESHOLD", "1.25"))

SETTINGS = Settings()
