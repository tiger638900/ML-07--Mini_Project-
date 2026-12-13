"""Central configuration and path management for STORMVAULT."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
EXPORTS_DIR = BASE_DIR / "exports"
DATABASE_DIR = BASE_DIR / "backend" / "database"
DB_PATH = DATABASE_DIR / "stormvault.db"

DATASET_FILENAME = "StormEvents_details-ftp_v1.0_d2024_c20261119.csv"

RANDOM_SEED = 42
MODEL_VERSION = "1.0.0"

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]
MONTH_TO_NUM = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}

WIND_EVENT_TYPES = {
    "Thunderstorm Wind",
    "High Wind",
    "Strong Wind",
    "Marine Thunderstorm Wind",
    "Marine High Wind",
    "Marine Strong Wind",
}

HAIL_EVENT_TYPES = {
    "Hail",
    "Marine Hail",
}

EXPECTED_COLUMNS = [
    "BEGIN_YEARMONTH", "BEGIN_DAY", "BEGIN_TIME", "END_YEARMONTH", "END_DAY",
    "END_TIME", "EPISODE_ID", "EVENT_ID", "STATE", "STATE_FIPS", "YEAR",
    "MONTH_NAME", "EVENT_TYPE", "CZ_TYPE", "CZ_FIPS", "CZ_NAME", "WFO",
    "BEGIN_DATE_TIME", "CZ_TIMEZONE", "END_DATE_TIME", "INJURIES_DIRECT",
    "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT", "DAMAGE_PROPERTY",
    "DAMAGE_CROPS", "SOURCE", "MAGNITUDE", "MAGNITUDE_TYPE", "FLOOD_CAUSE",
    "CATEGORY", "TOR_F_SCALE", "TOR_LENGTH", "TOR_WIDTH", "TOR_OTHER_WFO",
    "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS", "TOR_OTHER_CZ_NAME",
    "BEGIN_RANGE", "BEGIN_AZIMUTH", "BEGIN_LOCATION", "END_RANGE",
    "END_AZIMUTH", "END_LOCATION", "BEGIN_LAT", "BEGIN_LON", "END_LAT",
    "END_LON", "EPISODE_NARRATIVE", "EVENT_NARRATIVE", "DATA_SOURCE",
]

COLUMN_DESCRIPTIONS = {
    "BEGIN_YEARMONTH": "Event start year and month (YYYYMM)",
    "BEGIN_DAY": "Day of month when the event began",
    "BEGIN_TIME": "Local start time in HHMM 24-hour format",
    "END_YEARMONTH": "Event end year and month (YYYYMM)",
    "END_DAY": "Day of month when the event ended",
    "END_TIME": "Local end time in HHMM 24-hour format",
    "EPISODE_ID": "NOAA weather episode identifier grouping related events",
    "EVENT_ID": "Unique NOAA storm event identifier",
    "STATE": "US state, territory, or marine zone name",
    "STATE_FIPS": "FIPS state code",
    "YEAR": "Four-digit event year (2024)",
    "MONTH_NAME": "Calendar month name",
    "EVENT_TYPE": "NOAA Storm Events hazard category (50 distinct types)",
    "CZ_TYPE": "County/Parish (C) or NWS Forecast Zone (Z)",
    "CZ_FIPS": "County or zone FIPS identifier",
    "CZ_NAME": "County, parish, or forecast zone name",
    "WFO": "National Weather Service Weather Forecast Office code",
    "BEGIN_DATE_TIME": "Formatted local start date and time",
    "CZ_TIMEZONE": "Time zone offset of the reporting county/zone",
    "END_DATE_TIME": "Formatted local end date and time",
    "INJURIES_DIRECT": "Direct injuries attributed to the event (outcome variable)",
    "INJURIES_INDIRECT": "Indirect injuries attributed to the event (outcome variable)",
    "DEATHS_DIRECT": "Direct fatalities attributed to the event (outcome variable)",
    "DEATHS_INDIRECT": "Indirect fatalities attributed to the event (outcome variable)",
    "DAMAGE_PROPERTY": "Reported property damage string (e.g. 0.00K, 2.50K, 1.00M)",
    "DAMAGE_CROPS": "Reported crop damage string (excluded from property damage predictors)",
    "SOURCE": "Reporting source (e.g., Public, Mesonet, NWS Storm Survey)",
    "MAGNITUDE": "Measured or estimated intensity (knots for wind, inches for hail)",
    "MAGNITUDE_TYPE": "Wind measurement type: EG, MG, MS, ES",
    "FLOOD_CAUSE": "Primary cause reported for flood/flash flood events",
    "CATEGORY": "Tropical cyclone Saffir-Simpson category when applicable",
    "TOR_F_SCALE": "Enhanced Fujita tornado rating (post-survey)",
    "TOR_LENGTH": "Tornado path length in miles (post-survey)",
    "TOR_WIDTH": "Tornado path width in yards (post-survey)",
    "TOR_OTHER_WFO": "Adjacent WFO if tornado crossed office boundaries",
    "TOR_OTHER_CZ_STATE": "Adjacent state if tornado crossed boundaries",
    "TOR_OTHER_CZ_FIPS": "Adjacent county FIPS if tornado crossed boundaries",
    "TOR_OTHER_CZ_NAME": "Adjacent county name if tornado crossed boundaries",
    "BEGIN_RANGE": "Distance in miles from reference location at start",
    "BEGIN_AZIMUTH": "Compass azimuth from reference location at start",
    "BEGIN_LOCATION": "Reference city/landmark at event start",
    "END_RANGE": "Distance in miles from reference location at end",
    "END_AZIMUTH": "Compass azimuth from reference location at end",
    "END_LOCATION": "Reference city/landmark at event end",
    "BEGIN_LAT": "Starting latitude (decimal degrees, available for point/county events)",
    "BEGIN_LON": "Starting longitude (decimal degrees, available for point/county events)",
    "END_LAT": "Ending latitude (decimal degrees)",
    "END_LON": "Ending longitude (decimal degrees)",
    "EPISODE_NARRATIVE": "Broad meteorological narrative for the episode",
    "EVENT_NARRATIVE": "Detailed event description (excluded to avoid outcome leakage)",
    "DATA_SOURCE": "NOAA data ingestion source code",
}


def resolve_dataset_path() -> Path:
    """Return the path to the NOAA 2024 CSV file."""
    data_candidate = DATA_DIR / DATASET_FILENAME
    if data_candidate.exists():
        return data_candidate
    root_candidate = BASE_DIR / DATASET_FILENAME
    if root_candidate.exists():
        return root_candidate
    raise FileNotFoundError(
        f"Dataset {DATASET_FILENAME} not found in {DATA_DIR} or {BASE_DIR}."
    )


def ensure_directories() -> None:
    """Create required output directories if missing."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, EXPORTS_DIR, DATABASE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
