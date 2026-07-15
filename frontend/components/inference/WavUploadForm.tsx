"use client";

import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { AUDIO_TYPES, iconForTarget, labelForTarget } from "@/lib/types";
import { FileDropzone } from "@/components/FileDropzone";
import { ProbBarChart } from "@/components/charts/ProbBarChart";
import { WaveformChart } from "@/components/charts/WaveformChart";
import { InferenceReportButton } from "@/components/inference/InferenceReportButton";

export function WavUploadForm({ modelName }: { modelName: string }) {
  const { data: metadata } = useQuery({ queryKey: ["model-metadata"], queryFn: api.getModelMetadata });
  const targetColumn = metadata?.available ? metadata.target_column : "covid_status";
  const [files, setFiles] = useState<Partial<Record<string, File>>>({});
  const [age, setAge] = useState(30);
  const [gender, setGender] = useState<"남성" | "여성">("남성");
  const [diabetes, setDiabetes] = useState(false);
  const [asthma, setAsthma] = useState(false);
  const [smoker, setSmoker] = useState(false);
  const [ht, setHt] = useState(false);
  const [fever, setFever] = useState(false);
  const [showFeatures, setShowFeatures] = useState(false);

  const mutation = useMutation({
    mutationFn: () =>
      api.inferenceWav(modelName, files, { age, gender, diabetes, asthma, smoker, ht, fever }),
  });

  const hasAnyFile = Object.values(files).some(Boolean);

  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        각 음성 유형별로 WAV 파일을 업로드하세요. 일부만 업로드해도 추론 가능합니다.
      </p>
      <div className="grid grid-cols-3 gap-3">
        {AUDIO_TYPES.map((type) => (
          <FileDropzone
            key={type}
            label={type}
            file={files[type] ?? null}
            onChange={(f) => setFiles((prev) => ({ ...prev, [type]: f ?? undefined }))}
          />
        ))}
      </div>

      <h3 className="text-sm font-semibold pt-2">참여자 정보 (선택사항)</h3>
      <div className="grid grid-cols-3 gap-4">
        <div className="space-y-2">
          <label className="block text-xs text-zinc-500">나이</label>
          <input
            type="number"
            min={1}
            max={120}
            value={age}
            onChange={(e) => setAge(Number(e.target.value))}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          />
          <label className="block text-xs text-zinc-500">성별</label>
          <select
            value={gender}
            onChange={(e) => setGender(e.target.value as "남성" | "여성")}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          >
            <option>남성</option>
            <option>여성</option>
          </select>
        </div>
        <div className="space-y-1 text-sm">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={diabetes} onChange={(e) => setDiabetes(e.target.checked)} /> 당뇨
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={asthma} onChange={(e) => setAsthma(e.target.checked)} /> 천식
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={smoker} onChange={(e) => setSmoker(e.target.checked)} /> 흡연
          </label>
        </div>
        <div className="space-y-1 text-sm">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={ht} onChange={(e) => setHt(e.target.checked)} /> 고혈압
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={fever} onChange={(e) => setFever(e.target.checked)} /> 발열
          </label>
        </div>
      </div>

      <button
        onClick={() => mutation.mutate()}
        disabled={mutation.isPending || !hasAnyFile}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "특징 추출 및 예측 중..." : "추론 실행"}
      </button>
      {!hasAnyFile && <p className="text-amber-600 text-sm">최소 1개 이상의 음성 파일을 업로드하세요.</p>}
      {mutation.isError && <p className="text-red-600 text-sm">{(mutation.error as Error).message}</p>}

      {mutation.data && (
        <div className="space-y-6 pt-4">
          <div className="grid grid-cols-3 gap-6">
            <div>
              <p className="font-medium">
                {iconForTarget(targetColumn, mutation.data.predicted_label)}{" "}
                {labelForTarget(targetColumn, mutation.data.predicted_label)}
              </p>
              <p className="text-xs text-zinc-500">모델: {modelName}</p>
            </div>
            <div className="col-span-2">
              <ProbBarChart probabilities={mutation.data.probabilities} predictedLabel={mutation.data.predicted_label} />
            </div>
          </div>

          {Object.keys(mutation.data.waveforms).length > 0 && (
            <div>
              <h3 className="text-sm font-semibold mb-2">업로드된 음성 파형</h3>
              <div className="grid grid-cols-3 gap-4">
                {Object.entries(mutation.data.waveforms).map(([type, wf]) => (
                  <div key={type}>
                    <p className="text-xs text-zinc-500 mb-1">{type}</p>
                    <WaveformChart samples={wf.samples} sr={wf.sr} />
                  </div>
                ))}
              </div>
            </div>
          )}

          <div>
            <button
              onClick={() => setShowFeatures((v) => !v)}
              className="text-sm underline text-zinc-500"
            >
              추출된 특징 상세 보기 {showFeatures ? "▲" : "▼"}
            </button>
            {showFeatures && (
              <pre className="mt-2 max-h-64 overflow-auto rounded bg-zinc-100 dark:bg-zinc-800 p-3 text-xs">
                {JSON.stringify(mutation.data.extracted_features_nonzero, null, 2)}
              </pre>
            )}
          </div>

          <InferenceReportButton
            enabled
            payload={{
              mode: "wav",
              model_name: modelName,
              generated_at: new Date().toLocaleString("ko-KR"),
              predicted_label: mutation.data.predicted_label,
              probabilities: mutation.data.probabilities,
              extracted_features_nonzero: mutation.data.extracted_features_nonzero,
              demographics: { age, gender, diabetes, asthma, smoker, ht, fever },
            }}
          />
        </div>
      )}
    </div>
  );
}
