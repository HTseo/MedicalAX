"""
X(특징) 체크박스 키 <-> 실제 features.csv 컬럼 매핑, Y(타깃) 후보 목록.
체크박스 키→컬럼 목록 변환은 항상 서버에서 처리한다(클라이언트가 817개 컬럼명을
알 필요 없이 9개 음성유형 + 7개 인구통계 체크박스 키만 주고받으면 되도록).
"""

# feature_extraction.py의 AUDIO_TYPES를 컬럼 접두어 형태(하이픈->언더스코어)로 표현.
AUDIO_TYPE_GROUPS = [
    "breathing_deep",
    "breathing_shallow",
    "cough_heavy",
    "cough_shallow",
    "counting_fast",
    "counting_normal",
    "vowel_a",
    "vowel_e",
    "vowel_o",
]

DEMOGRAPHIC_COLS = ["age", "gender", "diabetes", "asthma", "smoker", "ht", "fever"]

TARGET_CANDIDATES = ["covid_status", "gender", "diabetes", "asthma", "smoker", "ht", "fever"]

ALL_FEATURE_GROUP_KEYS = AUDIO_TYPE_GROUPS + DEMOGRAPHIC_COLS


def resolve_feature_columns(df_columns, target_column: str, selected_groups: list) -> list:
    """체크박스 키 목록(selected_groups)을 실제 특징 컬럼 목록으로 변환.
    target_column으로 선택된 컬럼은 X에서 자동 제외한다."""
    df_columns = list(df_columns)
    resolved = []

    for key in selected_groups:
        if key == target_column:
            continue
        if key in AUDIO_TYPE_GROUPS:
            prefix = f"{key}__"
            resolved.extend(c for c in df_columns if c.startswith(prefix))
        elif key in DEMOGRAPHIC_COLS:
            if key in df_columns:
                resolved.append(key)

    # 순서 유지하며 중복 제거
    seen = set()
    ordered = []
    for c in resolved:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered
