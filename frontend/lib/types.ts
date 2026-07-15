export type DatasetSummary =
  | { available: false }
  | {
      available: true;
      participant_count: number;
      feature_count: number;
      class_count: number;
      class_distribution: Record<string, number>;
      age_histogram: { bins: number[]; counts: number[] };
      gender_distribution: Record<string, number>;
      comorbidity_distribution: Record<string, number>;
    };

export type DatasetSplit =
  | { available: false }
  | { available: true; train_count: number; test_count: number };

export type ModelMetrics = {
  accuracy: number;
  f1_weighted: number;
  f1_macro: number;
  cv_f1_mean: number;
  cv_f1_std: number;
};

export type ModelsComparison =
  | { available: false }
  | {
      available: true;
      models: Record<string, ModelMetrics>;
      best_model: string;
      final_model: string | null;
    };

export type ClassificationReport = Record<
  string,
  { precision: number; recall: number; "f1-score": number; support: number } | number
>;

export type ModelListEntry = { name: string; file: string; size_kb: number; is_final: boolean };

export type ProbabilityMap = Record<string, number>;

export type ParticipantInferenceResult = {
  predicted_label: string;
  actual_label: string;
  correct: boolean;
  probabilities: ProbabilityMap;
  participant_info: Record<string, number>;
};

export type CsvInferenceRow = {
  id: string | number;
  predicted: string;
  actual: string | null;
  match: boolean | null;
  probabilities: ProbabilityMap;
};

export type CsvInferenceResult = {
  row_count: number;
  accuracy: number | null;
  results: CsvInferenceRow[];
  prediction_distribution: Record<string, number>;
};

export type WavInferenceResult = {
  predicted_label: string;
  probabilities: ProbabilityMap;
  extracted_features_nonzero: Record<string, number>;
  waveforms: Record<string, { sr: number; samples: number[] }>;
};

export type PipelineJobStatus = {
  job_id: string;
  status: "running" | "done" | "error";
  returncode: number | null;
  stdout_tail: string;
  started_at: string | null;
  finished_at: string | null;
};

export type Text2SqlQueryResult = {
  sql: string;
  columns: string[];
  rows: Record<string, unknown>[];
  row_count: number;
  chart: { type: "bar" | "barh" | null; label_col: string | null; value_col: string | null } | null;
  summary: string | null;
  error: string | null;
};

export type Text2SqlExplore = {
  country_distribution: { country: string; count: number }[];
  preview: Record<string, unknown>[];
};

export type RagDocument = { id: string; category: string; text: string; score: number };

export type RagQueryResult = {
  retrieved: RagDocument[];
  answer: string | null;
  error: string | null;
};

export type RagCorpusStats = { total_documents: number; by_category: Record<string, number> };

export type DataStatus = {
  participant_count: number;
  audio_folder_count: number;
  missing_audio_count: number;
  missing_audio_sample: string[];
  orphaned_audio_count: number;
  orphaned_audio_sample: string[];
};

export type MetadataUploadResult = { added: number; ids: string[] };

export type ParticipantAddResult = { participant_id: string; audio_files_saved: number };

export type AudioFolderUploadResult = {
  participants_touched: string[];
  files_saved: number;
  files_skipped: number;
};

export const LLM_PROVIDERS = [
  "Groq - Llama 3.3 70B",
  "Groq - Llama 3.1 8B",
  "Groq - Gemma 2 9B",
  "Groq - Mixtral 8x7B",
] as const;

export type LlmProvider = (typeof LLM_PROVIDERS)[number];

export const AUDIO_TYPES = [
  "breathing-deep",
  "breathing-shallow",
  "cough-heavy",
  "cough-shallow",
  "counting-fast",
  "counting-normal",
  "vowel-a",
  "vowel-e",
  "vowel-o",
] as const;

export const STATUS_LABEL_KR: Record<string, string> = {
  healthy: "건강",
  resp_illness_not_identified: "호흡기 질환 (미확인)",
  no_resp_illness_exposed: "호흡기 질환 없음 (노출됨)",
};

export const STATUS_ICON: Record<string, string> = {
  healthy: "🟢",
  resp_illness_not_identified: "🔴",
  no_resp_illness_exposed: "🟡",
};

// ── App 1: 변수 선택 / 알고리즘 선택 / 최종모델 ──

export const TARGET_CANDIDATES = ["covid_status", "gender", "diabetes", "asthma", "smoker", "ht", "fever"] as const;
export type TargetColumn = (typeof TARGET_CANDIDATES)[number];

export const TARGET_LABEL_KR: Record<TargetColumn, string> = {
  covid_status: "COVID 상태 (기본값)",
  gender: "성별",
  diabetes: "당뇨",
  asthma: "천식",
  smoker: "흡연",
  ht: "고혈압",
  fever: "발열",
};

export const DEMOGRAPHIC_COLUMNS = ["age", "gender", "diabetes", "asthma", "smoker", "ht", "fever"] as const;

export const SCALER_TYPES = ["standard", "minmax", "robust", "none"] as const;
export type ScalerType = (typeof SCALER_TYPES)[number];
export const SCALER_LABEL_KR: Record<ScalerType, string> = {
  standard: "표준화 (StandardScaler)",
  minmax: "정규화 (MinMax)",
  robust: "로버스트 (Robust)",
  none: "전처리 없음",
};

export const ALGORITHMS = ["random_forest", "xgboost", "lightgbm", "svm", "logistic_regression", "mlp"] as const;
export type Algorithm = (typeof ALGORITHMS)[number];
export const ALGORITHM_LABEL_KR: Record<Algorithm, string> = {
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  lightgbm: "LightGBM",
  svm: "SVM",
  logistic_regression: "Logistic Regression",
  mlp: "PyTorch MLP (딥러닝)",
};

export const ENSEMBLE_METHODS = ["voting", "stacking"] as const;
export type EnsembleMethod = (typeof ENSEMBLE_METHODS)[number];
export const ENSEMBLE_LABEL_KR: Record<EnsembleMethod, string> = {
  voting: "보팅 (Voting)",
  stacking: "스태킹 (Stacking)",
};

export type AudioFeatureGroup = {
  key: string;
  label: string;
  column_count: number;
};

export type TrainingOptions = {
  target_columns: TargetColumn[];
  feature_groups: { audio: AudioFeatureGroup[]; demographic: string[] };
  scalers: ScalerType[];
  algorithms: Algorithm[];
};

export type TrainConfigRequest = {
  target_column: TargetColumn;
  feature_groups: string[];
  scaler: ScalerType;
  test_size: number;
  algorithms: Algorithm[];
  mlp_hidden_sizes?: number[] | null;
  mlp_epochs?: number | null;
};

export type ModelMetadata =
  | { available: false }
  | {
      available: true;
      target_column: string;
      class_labels: string[];
      feature_groups_selected: string[];
      scaler_type: ScalerType;
      test_size: number;
      algorithms_trained: string[];
      trained_at: string;
      row_counts: Record<string, number>;
      stratified_split: boolean;
      final_model: string | null;
      ensembles: { name: string; file: string; method: EnsembleMethod; base_models: string[] }[];
    };

export type EnsembleBuildResult = {
  file: string;
  display_name: string;
  metrics: ModelMetrics & { classification_report: ClassificationReport };
};

// Y가 covid_status가 아닐 때(성별/기저질환 등 이진 타깃)의 라벨 한글화.
// covid_status는 기존 STATUS_LABEL_KR/STATUS_ICON을 그대로 사용.
export const TARGET_LABEL_MAPS: Record<TargetColumn, Record<string, string>> = {
  covid_status: STATUS_LABEL_KR,
  gender: { male: "남성", female: "여성", "1": "남성", "0": "여성" },
  diabetes: { "0": "없음", "1": "있음" },
  asthma: { "0": "없음", "1": "있음" },
  smoker: { "0": "비흡연", "1": "흡연" },
  ht: { "0": "정상", "1": "고혈압" },
  fever: { "0": "없음", "1": "있음" },
};

export const TARGET_ICON_MAPS: Record<TargetColumn, Record<string, string>> = {
  covid_status: STATUS_ICON,
  gender: {},
  diabetes: {},
  asthma: {},
  smoker: {},
  ht: {},
  fever: {},
};

export function labelForTarget(targetColumn: string, value: string): string {
  const map = TARGET_LABEL_MAPS[targetColumn as TargetColumn];
  return map?.[value] ?? value;
}

export function iconForTarget(targetColumn: string, value: string): string {
  const map = TARGET_ICON_MAPS[targetColumn as TargetColumn];
  return map?.[value] ?? "⚪";
}

// ── App 2: 추론 PDF 보고서 ──

export type InferenceReportRequest = {
  mode: "participant" | "csv" | "wav";
  model_name: string;
  generated_at?: string;
  participant_id?: string;
  predicted_label?: string;
  actual_label?: string;
  correct?: boolean;
  probabilities?: ProbabilityMap;
  participant_info?: Record<string, number>;
  row_count?: number;
  accuracy?: number | null;
  prediction_distribution?: Record<string, number>;
  results?: CsvInferenceRow[];
  extracted_features_nonzero?: Record<string, number>;
  demographics?: Record<string, unknown>;
};
