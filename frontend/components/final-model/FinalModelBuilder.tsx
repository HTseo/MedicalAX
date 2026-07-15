"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { ENSEMBLE_LABEL_KR, ENSEMBLE_METHODS, type EnsembleMethod } from "@/lib/types";
import { ModelSelect } from "@/components/ModelSelect";

type Mode = "single" | "ensemble";

export function FinalModelBuilder() {
  const queryClient = useQueryClient();
  const { data: metadata } = useQuery({ queryKey: ["model-metadata"], queryFn: api.getModelMetadata });
  const { data: candidates } = useQuery({ queryKey: ["ensemble-candidates"], queryFn: api.ensembleCandidates });

  const [mode, setMode] = useState<Mode>("single");
  const [singleModel, setSingleModel] = useState("Random Forest");
  const [selectedCandidates, setSelectedCandidates] = useState<string[]>([]);
  const [method, setMethod] = useState<EnsembleMethod>("voting");
  const [outputName, setOutputName] = useState("");

  const setFinalMutation = useMutation({
    mutationFn: (modelName: string) => api.setFinalModel(modelName),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["model-metadata"] });
      queryClient.invalidateQueries({ queryKey: ["models-list"] });
      queryClient.invalidateQueries({ queryKey: ["models-comparison"] });
    },
  });

  const buildMutation = useMutation({
    mutationFn: () => api.buildEnsemble(selectedCandidates, method, outputName || `${method}_ensemble`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models-list"] });
      queryClient.invalidateQueries({ queryKey: ["models-comparison"] });
      queryClient.invalidateQueries({ queryKey: ["ensemble-candidates"] });
      queryClient.invalidateQueries({ queryKey: ["model-metadata"] });
      setSelectedCandidates([]);
      setOutputName("");
    },
  });

  function toggleCandidate(name: string) {
    setSelectedCandidates((prev) => (prev.includes(name) ? prev.filter((n) => n !== name) : [...prev, name]));
  }

  const currentFinal = metadata?.available ? metadata.final_model : null;

  return (
    <div className="space-y-6">
      <div className="rounded border border-black/10 dark:border-white/15 p-3 text-sm">
        현재 최종모델:{" "}
        <span className="font-medium">{currentFinal ?? "미설정 (모델 평가의 best_model이 기본값으로 사용됨)"}</span>
      </div>

      <div className="flex gap-2 border-b border-black/10 dark:border-white/15">
        {[
          { key: "single" as const, label: "기존 모델 하나 선택" },
          { key: "ensemble" as const, label: "앙상블 구성" },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setMode(t.key)}
            className={`px-4 py-2 text-sm ${
              mode === t.key ? "border-b-2 border-blue-600 font-medium" : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {mode === "single" && (
        <div className="space-y-3">
          <ModelSelect value={singleModel} onChange={setSingleModel} />
          <button
            onClick={() => setFinalMutation.mutate(singleModel)}
            disabled={setFinalMutation.isPending}
            className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50 block"
          >
            {setFinalMutation.isPending ? "설정 중..." : "이 모델을 최종모델로 설정"}
          </button>
          {setFinalMutation.isSuccess && <p className="text-green-600 text-sm">최종모델로 설정되었습니다.</p>}
          {setFinalMutation.isError && (
            <p className="text-red-600 text-sm">{(setFinalMutation.error as Error).message}</p>
          )}
        </div>
      )}

      {mode === "ensemble" && (
        <div className="space-y-4">
          <p className="text-sm text-zinc-500 dark:text-zinc-400">2개 이상의 모델을 선택해 앙상블을 구성하세요.</p>
          <div className="grid grid-cols-3 gap-2">
            {candidates?.map((m) => (
              <label key={m.name} className="flex items-center gap-2 text-sm rounded border border-black/10 dark:border-white/15 p-2">
                <input
                  type="checkbox"
                  checked={selectedCandidates.includes(m.name)}
                  onChange={() => toggleCandidate(m.name)}
                />
                {m.name}
              </label>
            ))}
          </div>

          <div className="flex items-center gap-4">
            <span className="text-sm">방식:</span>
            {ENSEMBLE_METHODS.map((m) => (
              <label key={m} className="flex items-center gap-1 text-sm">
                <input type="radio" checked={method === m} onChange={() => setMethod(m)} />
                {ENSEMBLE_LABEL_KR[m]}
              </label>
            ))}
          </div>

          <input
            type="text"
            placeholder="앙상블 이름 (예: 보팅 앙상블 1)"
            value={outputName}
            onChange={(e) => setOutputName(e.target.value)}
            className="w-full max-w-md rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          />

          <button
            onClick={() => buildMutation.mutate()}
            disabled={buildMutation.isPending || selectedCandidates.length < 2}
            className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50 block"
          >
            {buildMutation.isPending ? "빌드 중..." : "앙상블 빌드"}
          </button>
          {selectedCandidates.length < 2 && (
            <p className="text-amber-600 text-sm">최소 2개 이상의 모델을 선택하세요.</p>
          )}
          {buildMutation.isError && <p className="text-red-600 text-sm">{(buildMutation.error as Error).message}</p>}

          {buildMutation.isSuccess && (
            <div className="rounded border border-black/10 dark:border-white/15 p-3 text-sm space-y-2">
              <p className="text-green-600">
                앙상블 &apos;{buildMutation.data.display_name}&apos; 생성 완료 (Accuracy{" "}
                {buildMutation.data.metrics.accuracy}, F1(weighted) {buildMutation.data.metrics.f1_weighted})
              </p>
              <button
                onClick={() => setFinalMutation.mutate(buildMutation.data.display_name)}
                disabled={setFinalMutation.isPending}
                className="rounded border border-black/15 dark:border-white/20 text-sm px-3 py-1.5 disabled:opacity-50"
              >
                이 앙상블을 최종모델로 설정
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
