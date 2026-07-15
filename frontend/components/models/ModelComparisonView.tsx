"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { DataTable } from "@/components/DataTable";
import { ResultImage } from "@/components/ResultImage";

export function ModelComparisonView() {
  const { data: comparison, isLoading } = useQuery({
    queryKey: ["models-comparison"],
    queryFn: api.modelsComparison,
  });
  const modelNames = comparison?.available ? Object.keys(comparison.models) : [];
  const [selected, setSelected] = useState<string>("");
  const activeModel = selected || modelNames[0] || "";

  const { data: report } = useQuery({
    queryKey: ["model-report", activeModel],
    queryFn: () => api.modelReport(activeModel),
    enabled: !!activeModel,
  });

  if (isLoading) return <p>불러오는 중...</p>;
  if (!comparison?.available) {
    return <p className="text-amber-600">학습 결과 없음. 사이드바에서 &apos;모델 학습&apos;을 실행하세요.</p>;
  }

  const rows = Object.entries(comparison.models).map(([name, m]) => ({
    모델: name,
    Accuracy: m.accuracy,
    "F1 (Weighted)": m.f1_weighted,
    "F1 (Macro)": m.f1_macro,
    "CV F1 Mean": m.cv_f1_mean,
    "CV F1 Std": m.cv_f1_std,
  }));

  const round = (n: number) => Math.round(n * 1000) / 1000;

  const reportRows = report
    ? Object.entries(report).map(([key, val]) => ({
        클래스: key,
        ...(typeof val === "number"
          ? { 값: round(val) }
          : {
              precision: round((val as { precision: number }).precision),
              recall: round((val as { recall: number }).recall),
              "f1-score": round((val as { "f1-score": number })["f1-score"]),
              support: (val as { support: number }).support,
            }),
      }))
    : [];
  const reportColumns = reportRows.length ? Object.keys(reportRows[0]) : [];

  return (
    <div className="space-y-6">
      <DataTable
        columns={["모델", "Accuracy", "F1 (Weighted)", "F1 (Macro)", "CV F1 Mean", "CV F1 Std"]}
        rows={rows}
        highlightMaxCols={["Accuracy", "F1 (Weighted)", "F1 (Macro)", "CV F1 Mean"]}
      />

      <div>
        <h2 className="text-sm font-semibold mb-2">모델별 성능 비교 차트</h2>
        <ResultImage filename="model_comparison.png" alt="모델별 성능 비교" />
      </div>

      <div>
        <h2 className="text-sm font-semibold mb-2">ROC Curve</h2>
        <ResultImage filename="roc_curves.png" alt="ROC Curve" />
      </div>

      <div>
        <h2 className="text-sm font-semibold mb-2">Classification Report</h2>
        <select
          className="rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm mb-3"
          value={activeModel}
          onChange={(e) => setSelected(e.target.value)}
        >
          {modelNames.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        {reportRows.length > 0 && <DataTable columns={reportColumns} rows={reportRows} />}
      </div>
    </div>
  );
}
