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

# 로컬 개발 시엔 프로젝트 venv 경로를, 그 외(예: Render 같은 배포 환경)에서는
# 현재 이 프로세스를 실행 중인 인터프리터(sys.executable)를 그대로 재사용한다.
# 하드코딩된 로컬 윈도우 venv 경로는 리눅스 배포 환경에서 존재하지 않아 subprocess
# 실행이 전부 실패하므로, PYTHON_EXECUTABLE 미지정 시 sys.executable을 기본값으로 쓴다.
_local_venv_python = os.path.join(os.path.dirname(BASE_DIR), ".venv", "Scripts", "python.exe")
PYTHON_EXECUTABLE = os.environ.get("PYTHON_EXECUTABLE") or (
    _local_venv_python if os.path.exists(_local_venv_python) else sys.executable
)

GROQ_API_KEY_DEFAULT = os.environ.get("GROQ_API_KEY", "")

FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000")
