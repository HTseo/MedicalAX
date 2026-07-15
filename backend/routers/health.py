import os
from fastapi import APIRouter

import config

router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
def health():
    return {
        "status": "ok",
        "features_csv": os.path.exists(config.FEATURES_PATH),
        "models_dir_populated": os.path.isdir(config.MODELS_DIR) and any(
            f.endswith(".pkl") for f in os.listdir(config.MODELS_DIR)
        ),
        "db_exists": os.path.exists(config.DB_PATH),
    }
