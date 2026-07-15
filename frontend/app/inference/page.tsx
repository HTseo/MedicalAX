"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { ModelSelect } from "@/components/ModelSelect";
import { ParticipantInferenceForm } from "@/components/inference/ParticipantInferenceForm";
import { CsvUploadForm } from "@/components/inference/CsvUploadForm";
import { WavUploadForm } from "@/components/inference/WavUploadForm";

type InputMode = "participant" | "csv" | "wav";

export default function InferencePage() {
  const { data: metadata } = useQuery({ queryKey: ["model-metadata"], queryFn: api.getModelMetadata });
  const [modelName, setModelName] = useState<string | null>(null);
  const [mode, setMode] = useState<InputMode>("participant");

  const finalModelName = metadata?.available ? metadata.final_model : null;
  const effectiveModelName = modelName ?? finalModelName ?? "Random Forest";

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">모델 추론 (Inference)</h1>

      <div className="flex items-center gap-4">
        <label className="text-sm font-medium">사용할 모델</label>
        <ModelSelect value={effectiveModelName} onChange={setModelName} />
        {!modelName && finalModelName && <span className="text-xs text-zinc-400">(최종모델 기본 적용됨)</span>}
      </div>

      <div className="flex gap-2 border-b border-black/10 dark:border-white/15">
        {[
          { key: "participant" as const, label: "기존 테스트 데이터에서 선택" },
          { key: "csv" as const, label: "CSV 파일 업로드" },
          { key: "wav" as const, label: "WAV 음성 파일 업로드" },
        ].map((tab) => (
          <button
            key={tab.key}
            onClick={() => setMode(tab.key)}
            className={`px-4 py-2 text-sm ${
              mode === tab.key
                ? "border-b-2 border-blue-600 font-medium"
                : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {mode === "participant" && <ParticipantInferenceForm modelName={effectiveModelName} />}
      {mode === "csv" && <CsvUploadForm modelName={effectiveModelName} />}
      {mode === "wav" && <WavUploadForm modelName={effectiveModelName} />}
    </div>
  );
}
