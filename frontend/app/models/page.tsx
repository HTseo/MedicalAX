"use client";

import { useState } from "react";
import { ModelComparisonView } from "@/components/models/ModelComparisonView";
import { ConfusionMatrixView } from "@/components/models/ConfusionMatrixView";
import { FeatureImportanceView } from "@/components/models/FeatureImportanceView";

type SubTab = "comparison" | "confusion" | "importance";

export default function ModelsPage() {
  const [tab, setTab] = useState<SubTab>("comparison");

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">모델 평가</h1>

      <div className="flex gap-2 border-b border-black/10 dark:border-white/15">
        {[
          { key: "comparison" as const, label: "성능 비교" },
          { key: "confusion" as const, label: "Confusion Matrix" },
          { key: "importance" as const, label: "Feature Importance" },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`px-4 py-2 text-sm ${
              tab === t.key ? "border-b-2 border-blue-600 font-medium" : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "comparison" && <ModelComparisonView />}
      {tab === "confusion" && <ConfusionMatrixView />}
      {tab === "importance" && <FeatureImportanceView />}
    </div>
  );
}
