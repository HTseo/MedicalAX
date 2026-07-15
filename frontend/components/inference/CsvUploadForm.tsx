"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { DataTable } from "@/components/DataTable";
import { SimpleBarChart } from "@/components/charts/SimpleBarChart";
import { InferenceReportButton } from "@/components/inference/InferenceReportButton";

export function CsvUploadForm({ modelName }: { modelName: string }) {
  const [file, setFile] = useState<File | null>(null);

  const mutation = useMutation({
    mutationFn: () => api.inferenceCsv(modelName, file as File),
  });

  const rows = mutation.data?.results.map((r) => ({
    ID: r.id,
    "예측 결과": r.predicted,
    ...(r.actual !== null ? { "실제 값": r.actual, "정답 여부": r.match ? "✅" : "❌" } : {}),
    ...Object.fromEntries(Object.entries(r.probabilities).map(([k, v]) => [`P(${k})`, v.toFixed(3)])),
  }));
  const columns = rows && rows.length > 0 ? Object.keys(rows[0]) : [];

  const distData = mutation.data
    ? Object.entries(mutation.data.prediction_distribution).map(([label, value]) => ({ label, value }))
    : [];

  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        features.csv와 동일한 형식의 CSV를 업로드하세요. 여러 행이면 일괄 추론합니다.
      </p>
      <input
        type="file"
        accept=".csv"
        onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        className="text-sm"
      />
      <button
        onClick={() => mutation.mutate()}
        disabled={mutation.isPending || !file}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50 block"
      >
        {mutation.isPending ? "추론 중..." : "일괄 추론 실행"}
      </button>

      {mutation.data && (
        <div className="space-y-4">
          {mutation.data.accuracy !== null && (
            <p className="font-medium">정확도: {(mutation.data.accuracy * 100).toFixed(1)}%</p>
          )}
          <p className="text-sm text-zinc-500 dark:text-zinc-400">{mutation.data.row_count}건 추론 완료</p>
          {rows && <DataTable columns={columns} rows={rows} />}
          <div>
            <h3 className="text-sm font-semibold mb-2">예측 결과 분포</h3>
            <SimpleBarChart data={distData} color="#2ecc71" />
          </div>
          <InferenceReportButton
            enabled
            payload={{
              mode: "csv",
              model_name: modelName,
              generated_at: new Date().toLocaleString("ko-KR"),
              row_count: mutation.data.row_count,
              accuracy: mutation.data.accuracy,
              prediction_distribution: mutation.data.prediction_distribution,
              results: mutation.data.results,
            }}
          />
        </div>
      )}
      {mutation.isError && <p className="text-red-600 text-sm">{(mutation.error as Error).message}</p>}
    </div>
  );
}
