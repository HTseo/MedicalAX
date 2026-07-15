import type {
  AudioFolderUploadResult,
  ClassificationReport,
  CsvInferenceResult,
  DataStatus,
  DatasetSplit,
  DatasetSummary,
  EnsembleBuildResult,
  EnsembleMethod,
  MetadataUploadResult,
  ModelListEntry,
  ModelMetadata,
  ModelsComparison,
  ParticipantAddResult,
  ParticipantInferenceResult,
  PipelineJobStatus,
  RagCorpusStats,
  RagQueryResult,
  Text2SqlExplore,
  Text2SqlQueryResult,
  TrainConfigRequest,
  TrainingOptions,
  InferenceReportRequest,
  WavInferenceResult,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

async function extractErrorMessage(res: Response, path: string): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
  } catch {
    // response body wasn't JSON; fall through to generic message
  }
  return `${path} 요청 실패 (${res.status})`;
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(await extractErrorMessage(res, path));
  return res.json();
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, path));
  return res.json();
}

async function postForm<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await extractErrorMessage(res, path));
  return res.json();
}

async function patchJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, path));
  return res.json();
}

async function postForBlob(path: string, body: unknown): Promise<Blob> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, path));
  return res.blob();
}

export const resultImageUrl = (filename: string) => `${API_BASE}/results/${filename}`;

export const api = {
  health: () => getJson<{ status: string; features_csv: boolean; models_dir_populated: boolean; db_exists: boolean }>(
    "/api/health"
  ),

  datasetSummary: () => getJson<DatasetSummary>("/api/dataset/summary"),
  datasetSplit: () => getJson<DatasetSplit>("/api/dataset/split"),

  modelsComparison: () => getJson<ModelsComparison>("/api/models/comparison"),
  modelReport: (modelName: string) =>
    getJson<ClassificationReport>(`/api/models/${encodeURIComponent(modelName)}/report`),
  modelsList: () => getJson<ModelListEntry[]>("/api/models/list"),

  inferenceParticipant: (modelName: string, participantId: string) =>
    postJson<ParticipantInferenceResult>("/api/inference/participant", {
      model_name: modelName,
      participant_id: participantId,
    }),

  inferenceCsv: (modelName: string, file: File) => {
    const fd = new FormData();
    fd.append("model_name", modelName);
    fd.append("file", file);
    return postForm<CsvInferenceResult>("/api/inference/csv", fd);
  },

  inferenceWav: (
    modelName: string,
    files: Partial<Record<string, File>>,
    demographics: {
      age: number;
      gender: "남성" | "여성";
      diabetes: boolean;
      asthma: boolean;
      smoker: boolean;
      ht: boolean;
      fever: boolean;
    }
  ) => {
    const fd = new FormData();
    fd.append("model_name", modelName);
    Object.entries(files).forEach(([type, file]) => {
      if (file) fd.append(type, file);
    });
    fd.append("age", String(demographics.age));
    fd.append("gender", demographics.gender === "남성" ? "male" : "female");
    fd.append("diabetes", String(demographics.diabetes));
    fd.append("asthma", String(demographics.asthma));
    fd.append("smoker", String(demographics.smoker));
    fd.append("ht", String(demographics.ht));
    fd.append("fever", String(demographics.fever));
    return postForm<WavInferenceResult>("/api/inference/wav", fd);
  },

  participantIds: () => getJson<string[]>("/api/inference/participant-ids"),

  pipelineExtractFeatures: () => postJson<{ job_id: string }>("/api/pipeline/extract-features", {}),
  pipelineTrain: () => postJson<{ job_id: string }>("/api/pipeline/train", {}),
  pipelineBuildDb: () => postJson<{ job_id: string }>("/api/pipeline/build-db", {}),
  pipelineStatus: (jobId: string) => getJson<PipelineJobStatus>(`/api/pipeline/status/${jobId}`),

  text2sqlConnectionTest: (provider: string, apiKey: string) =>
    postJson<{ connected: boolean; error?: string }>("/api/text2sql/connection-test", {
      provider,
      api_key: apiKey,
    }),
  text2sqlQuery: (provider: string, apiKey: string, question: string) =>
    postJson<Text2SqlQueryResult>("/api/text2sql/query", { provider, api_key: apiKey, question }),
  text2sqlSchema: () => getJson<{ schema: string; examples: string[] }>("/api/text2sql/schema"),
  text2sqlExplore: () => getJson<Text2SqlExplore>("/api/text2sql/explore"),

  ragCorpusStats: () => getJson<RagCorpusStats>("/api/rag/corpus-stats"),
  ragQuery: (provider: string, apiKey: string, question: string, topK = 5) =>
    postJson<RagQueryResult>("/api/rag/query", { provider, api_key: apiKey, question, top_k: topK }),

  dataStatus: () => getJson<DataStatus>("/api/data/status"),

  uploadMetadata: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return postForm<MetadataUploadResult>("/api/data/metadata", fd);
  },

  addParticipant: (
    fields: {
      participantId: string;
      age: number;
      gender: "남성" | "여성";
      covidStatus: string;
      diabetes: boolean;
      asthma: boolean;
      smoker: boolean;
      hypertension: boolean;
      fever: boolean;
    },
    files: Partial<Record<string, File>>
  ) => {
    const fd = new FormData();
    fd.append("participant_id", fields.participantId);
    fd.append("age", String(fields.age));
    fd.append("gender", fields.gender === "남성" ? "male" : "female");
    fd.append("covid_status", fields.covidStatus);
    fd.append("diabetes", String(fields.diabetes));
    fd.append("asthma", String(fields.asthma));
    fd.append("smoker", String(fields.smoker));
    fd.append("hypertension", String(fields.hypertension));
    fd.append("fever", String(fields.fever));
    Object.entries(files).forEach(([type, file]) => {
      if (file) fd.append(type, file);
    });
    return postForm<ParticipantAddResult>("/api/data/participant", fd);
  },

  uploadAudioFolder: (files: File[]) => {
    const fd = new FormData();
    files.forEach((file) => {
      const relPath = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      fd.append("files", file, relPath);
    });
    return postForm<AudioFolderUploadResult>("/api/data/audio-folder", fd);
  },

  trainingOptions: () => getJson<TrainingOptions>("/api/training/options"),
  trainingRun: (cfg: TrainConfigRequest) => postJson<{ job_id: string }>("/api/training/run", cfg),

  getModelMetadata: () => getJson<ModelMetadata>("/api/models/metadata"),
  setFinalModel: (modelName: string) => patchJson<ModelMetadata>("/api/models/final", { model_name: modelName }),

  ensembleCandidates: () => getJson<ModelListEntry[]>("/api/ensemble/candidates"),
  buildEnsemble: (baseModelNames: string[], method: EnsembleMethod, outputName: string) =>
    postJson<EnsembleBuildResult>("/api/ensemble/build", {
      base_model_names: baseModelNames,
      method,
      output_name: outputName,
    }),

  inferenceReport: (payload: InferenceReportRequest) => postForBlob("/api/reports/inference", payload),
};
