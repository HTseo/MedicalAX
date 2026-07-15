import io
import os
import sys
import uuid
from datetime import date

import pandas as pd

import config

sys.path.insert(0, config.BASE_DIR)
from feature_extraction import AUDIO_TYPES  # noqa: E402

RAW_COLUMNS = [
    "id", "l_c", "a", "record_date", "covid_status", "iF", "ep",
    "g", "l_s", "dT", "l_l", "diabetes", "asthma", "smoker", "ht", "fever",
]

VALID_COVID_STATUS = {"healthy", "resp_illness_not_identified", "no_resp_illness_exposed"}

GENDER_MAP = {
    "male": "male", "m": "male", "남성": "male", "남": "male",
    "female": "female", "f": "female", "여성": "female", "여": "female",
}

FRIENDLY_TEMPLATE_COLUMNS = [
    "id", "age", "gender", "covid_status", "diabetes", "asthma", "smoker", "hypertension", "fever",
]


class DataUploadError(Exception):
    pass


def _load_existing_raw_csv() -> pd.DataFrame:
    if os.path.exists(config.RAW_CSV_PATH):
        return pd.read_csv(config.RAW_CSV_PATH)
    return pd.DataFrame(columns=RAW_COLUMNS)


def parse_metadata_file(content: bytes, filename: str) -> pd.DataFrame:
    lower = filename.lower()
    try:
        if lower.endswith(".xlsx") or lower.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(content))
        else:
            df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise DataUploadError(f"파일을 읽을 수 없습니다: {e}")

    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _normalize_row(row: dict, existing_ids: set) -> dict:
    pid = str(row.get("id") or "").strip()
    if not pid or pid.lower() == "nan":
        pid = f"manual_{uuid.uuid4().hex[:16]}"
    while pid in existing_ids:
        pid = f"{pid}_{uuid.uuid4().hex[:4]}"
    existing_ids.add(pid)

    gender_raw = str(row.get("gender", "") or "").strip().lower()
    gender_norm = GENDER_MAP.get(gender_raw, "male")

    status = str(row.get("covid_status", "") or "").strip()
    if status not in VALID_COVID_STATUS:
        status = "healthy"

    def _flag(key):
        val = row.get(key, 0)
        try:
            return 1 if int(float(val)) else 0
        except (TypeError, ValueError):
            return 0

    return {
        "id": pid,
        "l_c": str(row.get("country", "") or ""),
        "a": row.get("age"),
        "record_date": str(row.get("record_date") or date.today().isoformat()),
        "covid_status": status,
        "iF": "True",
        "ep": "y",
        "g": gender_norm,
        "l_s": str(row.get("state", "") or ""),
        "dT": "web",
        "l_l": str(row.get("city", "") or ""),
        "diabetes": _flag("diabetes"),
        "asthma": _flag("asthma"),
        "smoker": _flag("smoker"),
        "ht": _flag("hypertension"),
        "fever": _flag("fever"),
    }


def append_metadata_rows(df: pd.DataFrame) -> dict:
    required = {"age", "gender", "covid_status"}
    missing = required - set(df.columns)
    if missing:
        raise DataUploadError(f"필수 컬럼이 없습니다: {', '.join(sorted(missing))} (템플릿을 참고하세요)")

    existing = _load_existing_raw_csv()
    existing_ids = set(existing["id"].astype(str)) if not existing.empty else set()

    new_rows = [_normalize_row(row.to_dict(), existing_ids) for _, row in df.iterrows()]
    if not new_rows:
        raise DataUploadError("추가할 행이 없습니다.")

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    combined = combined.reindex(columns=RAW_COLUMNS)
    os.makedirs(config.RAW_DIR, exist_ok=True)
    combined.to_csv(config.RAW_CSV_PATH, index=False)

    return {"added": len(new_rows), "ids": [r["id"] for r in new_rows]}


def add_single_participant(fields: dict, audio_files: dict) -> dict:
    """Append one metadata row and save its audio files under the same participant id."""
    existing = _load_existing_raw_csv()
    existing_ids = set(existing["id"].astype(str)) if not existing.empty else set()

    row = _normalize_row(fields, existing_ids)
    combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    combined = combined.reindex(columns=RAW_COLUMNS)
    os.makedirs(config.RAW_DIR, exist_ok=True)
    combined.to_csv(config.RAW_CSV_PATH, index=False)

    saved = save_audio_files_for_participant(row["id"], audio_files)

    return {"participant_id": row["id"], "audio_files_saved": saved}


def save_audio_files_for_participant(participant_id: str, files: dict) -> int:
    pdir = os.path.join(config.RAW_AUDIO_DIR, participant_id)
    os.makedirs(pdir, exist_ok=True)
    count = 0
    for audio_type, content in files.items():
        if audio_type not in AUDIO_TYPES or not content:
            continue
        with open(os.path.join(pdir, f"{audio_type}.wav"), "wb") as f:
            f.write(content)
        count += 1
    return count


def save_audio_folder_files(items: list) -> dict:
    """items: list of (relative_path, content_bytes). Groups files by their parent
    folder name (treated as participant id) and writes only recognized AUDIO_TYPES wavs."""
    touched_participants = set()
    saved = 0
    skipped = 0

    for rel_path, content in items:
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
        if len(parts) < 2:
            skipped += 1
            continue

        filename = parts[-1]
        participant_id = parts[-2]
        stem, ext = os.path.splitext(filename)
        if ext.lower() != ".wav" or stem not in AUDIO_TYPES:
            skipped += 1
            continue

        pdir = os.path.join(config.RAW_AUDIO_DIR, participant_id)
        os.makedirs(pdir, exist_ok=True)
        with open(os.path.join(pdir, filename), "wb") as f:
            f.write(content)

        touched_participants.add(participant_id)
        saved += 1

    return {
        "participants_touched": sorted(touched_participants),
        "files_saved": saved,
        "files_skipped": skipped,
    }


def get_status() -> dict:
    existing = _load_existing_raw_csv()
    csv_ids = set(existing["id"].astype(str)) if not existing.empty else set()

    folder_ids = set()
    if os.path.isdir(config.RAW_AUDIO_DIR):
        folder_ids = {
            name for name in os.listdir(config.RAW_AUDIO_DIR)
            if os.path.isdir(os.path.join(config.RAW_AUDIO_DIR, name))
        }

    missing_audio = sorted(csv_ids - folder_ids)
    orphaned_audio = sorted(folder_ids - csv_ids)

    return {
        "participant_count": len(csv_ids),
        "audio_folder_count": len(folder_ids),
        "missing_audio_count": len(missing_audio),
        "missing_audio_sample": missing_audio[:10],
        "orphaned_audio_count": len(orphaned_audio),
        "orphaned_audio_sample": orphaned_audio[:10],
    }
