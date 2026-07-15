from typing import Literal

from pydantic import BaseModel, Field


class ParticipantInferenceRequest(BaseModel):
    model_name: str
    participant_id: str


class Text2SqlConnectionRequest(BaseModel):
    provider: str
    api_key: str


class Text2SqlQueryRequest(BaseModel):
    provider: str
    api_key: str
    question: str


class RagQueryRequest(BaseModel):
    provider: str
    api_key: str
    question: str
    top_k: int = 5


class TrainConfigRequest(BaseModel):
    target_column: Literal["covid_status", "gender", "diabetes", "asthma", "smoker", "ht", "fever"] = "covid_status"
    feature_groups: list[str] = Field(min_length=1)
    scaler: Literal["standard", "minmax", "robust", "none"] = "standard"
    test_size: float = Field(0.2, ge=0.1, le=0.4)
    algorithms: list[Literal["random_forest", "xgboost", "lightgbm", "svm", "logistic_regression", "mlp"]] = Field(
        min_length=1
    )
    mlp_hidden_sizes: list[int] | None = None
    mlp_epochs: int | None = None


class EnsembleBuildRequest(BaseModel):
    base_model_names: list[str] = Field(min_length=2)
    method: Literal["voting", "stacking"]
    output_name: str
    weights: list[float] | None = None


class SetFinalModelRequest(BaseModel):
    model_name: str


class InferenceReportRequest(BaseModel):
    mode: Literal["participant", "csv", "wav"]
    model_name: str
    generated_at: str | None = None
    participant_id: str | None = None
    predicted_label: str | None = None
    actual_label: str | None = None
    correct: bool | None = None
    probabilities: dict[str, float] | None = None
    participant_info: dict[str, float] | None = None
    row_count: int | None = None
    accuracy: float | None = None
    prediction_distribution: dict[str, int] | None = None
    results: list[dict] | None = None
    extracted_features_nonzero: dict[str, float] | None = None
    demographics: dict | None = None
