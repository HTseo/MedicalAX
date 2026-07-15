"use client";

import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { iconForTarget, labelForTarget } from "@/lib/types";
import { ProbBarChart } from "@/components/charts/ProbBarChart";
import { InferenceReportButton } from "@/components/inference/InferenceReportButton";

export function ParticipantInferenceForm({ modelName }: { modelName: string }) {
  const { data: ids } = useQuery({ queryKey: ["participant-ids"], queryFn: api.participantIds });
  const { data: metadata } = useQuery({ queryKey: ["model-metadata"], queryFn: api.getModelMetadata });
  const [participantId, setParticipantId] = useState<string>("");

  const targetColumn = metadata?.available ? metadata.target_column : "covid_status";
  const effectiveParticipantId = participantId || ids?.[0] || "";

  const mutation = useMutation({
    mutationFn: () => api.inferenceParticipant(modelName, effectiveParticipantId),
  });

  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        학습에 사용된 features.csv에서 참여자를 선택하여 추론합니다.
      </p>
      <select
        className="w-full max-w-md rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
        value={effectiveParticipantId}
        onChange={(e) => setParticipantId(e.target.value)}
      >
        {ids?.map((id) => (
          <option key={id} value={id}>
            {id}
          </option>
        ))}
      </select>
      <button
        onClick={() => mutation.mutate()}
        disabled={mutation.isPending || !ids?.length}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "추론 중..." : "추론 실행"}
      </button>

      {mutation.data && (
        <>
          <div className="grid grid-cols-3 gap-6 pt-4">
            <div className="space-y-2">
              <p className="font-medium">
                {iconForTarget(targetColumn, mutation.data.predicted_label)} 예측:{" "}
                {labelForTarget(targetColumn, mutation.data.predicted_label)}
              </p>
              <p className="font-medium">
                {iconForTarget(targetColumn, mutation.data.actual_label)} 실제:{" "}
                {labelForTarget(targetColumn, mutation.data.actual_label)}
              </p>
              <p className="font-semibold">{mutation.data.correct ? "✅ 정답" : "❌ 오답"}</p>
            </div>
            <div className="col-span-2">
              <ProbBarChart probabilities={mutation.data.probabilities} predictedLabel={mutation.data.predicted_label} />
            </div>
          </div>
          <InferenceReportButton
            enabled
            payload={{
              mode: "participant",
              model_name: modelName,
              generated_at: new Date().toLocaleString("ko-KR"),
              participant_id: effectiveParticipantId,
              predicted_label: mutation.data.predicted_label,
              actual_label: mutation.data.actual_label,
              correct: mutation.data.correct,
              probabilities: mutation.data.probabilities,
              participant_info: mutation.data.participant_info,
            }}
          />
        </>
      )}
      {mutation.isError && <p className="text-red-600 text-sm">{(mutation.error as Error).message}</p>}
    </div>
  );
}
