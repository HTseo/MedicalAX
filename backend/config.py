import os
import sys
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # professor/
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))                # professor/backend/

# ml_wrappers.py(앙상블/PyTorch MLP 클래스 정의)가 학습 subprocess와 이 FastAPI 프로세스
# 양쪽에서 동일한 모듈 경로로 import되어야 pickle 로드가 가능하므로 여기서 경로를 추가한다.
sys.path.insert(0, BASE_DIR)

load_dotenv(os.path.join(BACKEND_DIR, ".env"))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_CSV_PATH = os.path.join(RAW_DIR, "20200413.csv")
RAW_AUDIO_DIR = os.path.join(RAW_DIR, "20200413")
FEATURES_PATH = os.path.join(DATA_DIR, "features", "features.csv")
TRAIN_PATH = os.path.join(DATA_DIR, "train", "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test", "test.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DB_PATH = os.path.join(BASE_DIR, "covid_audio.db")
FEATURE_EXTRACTION_SCRIPT = os.path.join(BASE_DIR, "feature_extraction.py")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train.py")
BUILD_DB_SCRIPT = os.path.join(BASE_DIR, "build_db.py")
TRAIN_CUSTOM_SCRIPT = os.path.join(BASE_DIR, "train_custom.py")

MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")
TRAIN_CONFIGS_DIR = os.path.join(DATA_DIR, "train_configs")
os.makedirs(TRAIN_CONFIGS_DIR, exist_ok=True)

PYTHON_EXECUTABLE = os.environ.get("PYTHON_EXECUTABLE") or os.path.join(
    os.path.dirname(BASE_DIR), ".venv", "Scripts", "python.exe"
)

GROQ_API_KEY_DEFAULT = os.environ.get("GROQ_API_KEY", "")

FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000")
