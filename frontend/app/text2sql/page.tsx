"use client";

import { useState } from "react";
import { NaturalLanguageQuery } from "@/components/text2sql/NaturalLanguageQuery";
import { DataExplore } from "@/components/text2sql/DataExplore";
import { QueryHistory, type HistoryEntry } from "@/components/text2sql/QueryHistory";
import { CategorizedExamples } from "@/components/text2sql/CategorizedExamples";
import type { Text2SqlQueryResult } from "@/lib/types";

type SubTab = "query" | "examples" | "explore" | "history";

export default function Text2SqlPage() {
  const [tab, setTab] = useState<SubTab>("query");
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [pendingQuestion, setPendingQuestion] = useState<string | undefined>(undefined);

  function handleResult(question: string, result: Text2SqlQueryResult) {
    if (result.error) return;
    setHistory((prev) => [
      ...prev,
      {
        질문: question,
        SQL: result.sql,
        결과행수: result.row_count,
        요약: result.summary && result.summary.length > 100 ? result.summary.slice(0, 100) + "..." : result.summary || "",
      },
    ]);
  }

  function handleUseQuestion(question: string) {
    setPendingQuestion(question);
    setTab("query");
  }

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Text-to-SQL 자연어 질의</h1>

      <div className="flex gap-2 border-b border-black/10 dark:border-white/15">
        {[
          { key: "query" as const, label: "자연어 질의" },
          { key: "examples" as const, label: "예시 질문 모음" },
          { key: "explore" as const, label: "데이터 탐색" },
          { key: "history" as const, label: "질의 히스토리" },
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

      {tab === "query" && <NaturalLanguageQuery onResult={handleResult} initialQuestion={pendingQuestion} />}
      {tab === "examples" && <CategorizedExamples onUseQuestion={handleUseQuestion} />}
      {tab === "explore" && <DataExplore />}
      {tab === "history" && <QueryHistory history={history} onClear={() => setHistory([])} />}
    </div>
  );
}
