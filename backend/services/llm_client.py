from openai import OpenAI

LLM_PROVIDERS = {
    "Groq - Llama 3.3 70B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "Groq - Llama 3.1 8B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.1-8b-instant"},
    "Groq - Gemma 2 9B": {"base_url": "https://api.groq.com/openai/v1", "model": "gemma2-9b-it"},
    "Groq - Mixtral 8x7B": {"base_url": "https://api.groq.com/openai/v1", "model": "mixtral-8x7b-32768"},
}

DB_SCHEMA_TEXT = """
CREATE TABLE participants (
    participant_id TEXT PRIMARY KEY,  -- 참여자 고유 ID
    country TEXT,                     -- 국가 ('India','Canada','United States','Argentina')
    age INTEGER,                      -- 나이 (19~72)
    record_date TEXT,                 -- 기록일자
    covid_status TEXT,                -- COVID 상태 ('healthy','resp_illness_not_identified','no_resp_illness_exposed')
    gender TEXT,                      -- 성별 ('male','female')
    state_province TEXT,              -- 주/도
    city TEXT,                        -- 도시
    diabetes INTEGER,                 -- 당뇨 (0 or 1)
    asthma INTEGER,                   -- 천식 (0 or 1)
    smoker INTEGER,                   -- 흡연 (0 or 1)
    hypertension INTEGER,             -- 고혈압 (0 or 1)
    fever INTEGER,                    -- 발열 (0 or 1)
    audio_file_count INTEGER,         -- 음성 파일 수 (0~9)
    age_group TEXT,                   -- 나이대 ('25세이하','26-35세','36-45세','46-55세','56세이상')
    comorbidity_count INTEGER         -- 기저질환 수 (0~3)
);
-- Total: 76 rows, COVID-19 음성 수집 참여자 데이터
-- covid_status 분포: healthy(66명), resp_illness_not_identified(5명), no_resp_illness_exposed(5명)
"""

FEW_SHOT = """
Q: 전체 참여자 수는?
SQL: SELECT COUNT(*) as 참여자수 FROM participants;

Q: 국가별 참여자 수는?
SQL: SELECT country, COUNT(*) as 인원수 FROM participants GROUP BY country ORDER BY 인원수 DESC;

Q: 기저질환이 있는 참여자 중 호흡기 질환자는?
SQL: SELECT * FROM participants WHERE comorbidity_count > 0 AND covid_status != 'healthy';

Q: 나이대별 COVID 상태 분포는?
SQL: SELECT age_group, covid_status, COUNT(*) as 인원수 FROM participants GROUP BY age_group, covid_status ORDER BY age_group, covid_status;

Q: 30세 이상 남성의 COVID 상태 분포는?
SQL: SELECT covid_status, COUNT(*) as 인원수 FROM participants WHERE age >= 30 AND gender = 'male' GROUP BY covid_status;

Q: 평균 나이가 가장 높은 COVID 상태는?
SQL: SELECT covid_status, ROUND(AVG(age), 1) as 평균나이, COUNT(*) as 인원수 FROM participants GROUP BY covid_status ORDER BY 평균나이 DESC;
"""

EXAMPLE_QUESTIONS = [
    "전체 참여자 수와 COVID 상태별 분포는?",
    "국가별 참여자 수는?",
    "30세 이상 남성의 COVID 상태 분포는?",
    "기저질환이 있는 참여자 중 호흡기 질환자는?",
    "나이대별 COVID 상태 분포는?",
    "여성 참여자의 평균 나이와 COVID 상태 분포는?",
    "인도의 주(state)별 참여자 수 Top 10은?",
    "흡연자 중 COVID 상태가 healthy가 아닌 사람은?",
]


class LlmError(Exception):
    pass


def _client(provider_cfg: dict, api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=provider_cfg["base_url"])


def test_connection(provider_name: str, api_key: str):
    cfg = LLM_PROVIDERS.get(provider_name)
    if cfg is None:
        raise LlmError(f"알 수 없는 LLM provider: {provider_name}")
    client = _client(cfg, api_key)
    client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": "Hi"}], max_tokens=5)


def text_to_sql(question: str, provider_name: str, api_key: str) -> str:
    cfg = LLM_PROVIDERS[provider_name]
    client = _client(cfg, api_key)
    prompt = (
        "You are a SQL expert. Convert the user's Korean question into a SQLite query.\n"
        "Use ONLY the schema below. Return ONLY the SQL query, nothing else.\n"
        "Always use Korean aliases for column names in SELECT when appropriate.\n\n"
        f"{DB_SCHEMA_TEXT}\n\nExamples:\n{FEW_SHOT}\n\nQ: {question}\nSQL:"
    )
    resp = client.chat.completions.create(
        model=cfg["model"], messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=500
    )
    sql = resp.choices[0].message.content.strip()
    return sql.replace("```sql", "").replace("```", "").strip()


def summarize_result(question: str, sql: str, result_text: str, provider_name: str, api_key: str) -> str:
    cfg = LLM_PROVIDERS[provider_name]
    client = _client(cfg, api_key)
    prompt = (
        "아래 SQL 쿼리 결과를 바탕으로 사용자 질문에 한국어로 간결하게 답변하세요.\n"
        "데이터에 기반한 팩트 중심으로 답변하고, 주요 인사이트가 있으면 추가하세요.\n\n"
        f"질문: {question}\nSQL: {sql}\n결과:\n{result_text}\n\n답변:"
    )
    resp = client.chat.completions.create(
        model=cfg["model"], messages=[{"role": "user", "content": prompt}], temperature=0.3, max_tokens=800
    )
    return resp.choices[0].message.content.strip()


def answer_with_rag(question: str, retrieved_docs: list, provider_name: str, api_key: str) -> str:
    cfg = LLM_PROVIDERS[provider_name]
    client = _client(cfg, api_key)
    context = "\n".join(f"[{i + 1}] ({d['category']}) {d['text']}" for i, d in enumerate(retrieved_docs))
    prompt = (
        "아래는 COVID-19 음성 분류 프로젝트에서 검색된 관련 정보입니다. 이 정보에 있는 내용만 근거로 "
        "한국어로 답변하세요. 정보에 없는 내용은 모른다고 답하고 추측하지 마세요. "
        "답변 마지막 줄에 실제로 활용한 정보의 번호를 [1], [2]처럼 표시하세요.\n\n"
        f"{context}\n\n질문: {question}\n답변:"
    )
    resp = client.chat.completions.create(
        model=cfg["model"], messages=[{"role": "user", "content": prompt}], temperature=0.2, max_tokens=800
    )
    return resp.choices[0].message.content.strip()
