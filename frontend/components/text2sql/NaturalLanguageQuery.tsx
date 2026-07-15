"use client";

import { useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLlmSettings } from "@/store/llmSettings";
import { SimpleBarChart } from "@/components/charts/SimpleBarChart";
import { DataTable } from "@/components/DataTable";
import { TEXT2SQL_EXAMPLES } from "@/lib/text2sqlExamples";
import type { Text2SqlQueryResult } from "@/lib/types";

const EXAMPLE_QUESTIONS = TEXT2SQL_EXAMPLES.map((e) => e.question);

export function NaturalLanguageQuery({
  onResult,
  initialQuestion,
}: {
  onResult: (question: string, result: Text2SqlQueryResult) => void;
  initialQuestion?: string;
}) {
  const { provider, apiKey, connected } = useLlmSettings();
  const [selectedExample, setSelectedExample] = useState("직접 입력");
  const [question, setQuestion] = useState("");

  useEffect(() => {
    if (initialQuestion) {
      setQuestion(initialQuestion);
      setSelectedExample(EXAMPLE_QUESTIONS.includes(initialQuestion) ? initialQuestion : "직접 입력");
    }
  }, [initialQuestion]);

  const mutation = useMutation({
    mutationFn: () => api.text2sqlQuery(provider, apiKey, question),
    onSuccess: (result) => onResult(question, result),
  });

  const effectiveQuestion = selectedExample === "직접 입력" ? question : selectedExample;

  const chartData =
    mutation.data?.chart && mutation.data.rows.length > 0
      ? mutation.data.rows.map((row) => ({
          label: String(row[mutation.data!.chart!.label_col as string]),
          value: Number(row[mutation.data!.chart!.value_col as string]),
        }))
      : [];

  return (
    <div className="space-y-4">
      <select
        className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
        value={selectedExample}
        onChange={(e) => {
          setSelectedExample(e.target.value);
          if (e.target.value !== "직접 입력") setQuestion(e.target.value);
        }}
      >
        <option>직접 입력</option>
        {EXAMPLE_QUESTIONS.map((q) => (
          <option key={q} value={q}>
            {q}
          </option>
        ))}
      </select>
      <input
        type="text"
        placeholder="질문을 입력하세요"
        value={effectiveQuestion}
        onChange={(e) => {
          setSelectedExample("직접 입력");
          setQuestion(e.target.value);
        }}
        className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
      />
      <button
        onClick={() => mutation.mutate()}
        disabled={!connected || !effectiveQuestion || mutation.isPending}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "조회 중..." : "조회"}
      </button>
      {!connected && <p className="text-amber-600 text-sm">먼저 사이드바에서 API Key를 입력하고 연결 확인을 해주세요.</p>}

      {mutation.data && (
        <div className="space-y-4 pt-2">
          <div>
            <p className="text-sm font-medium mb-1">생성된 SQL:</p>
            <pre className="rounded bg-zinc-100 dark:bg-zinc-800 p-3 text-xs overflow-x-auto">{mutation.data.sql}</pre>
          </div>

          {mutation.data.error ? (
            <p className="text-red-600 text-sm">SQL 실행 오류: {mutation.data.error}</p>
          ) : (
            <>
              <p className="text-sm font-medium">조회 결과 ({mutation.data.row_count}행)</p>
              <DataTable
                columns={mutation.data.columns}
                rows={mutation.data.rows.map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, v])))}
              />
              {chartData.length > 0 && (
                <SimpleBarChart
                  data={chartData}
                  horizontal={mutation.data.chart?.type === "barh"}
                  angledLabels={mutation.data.chart?.type === "bar"}
                />
              )}
              {mutation.data.summary && (
                <div className="rounded bg-blue-50 dark:bg-blue-950/40 p-3 text-sm">{mutation.data.summary}</div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
