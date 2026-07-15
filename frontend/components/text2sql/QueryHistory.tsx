"use client";

import { DataTable } from "@/components/DataTable";

export type HistoryEntry = {
  질문: string;
  SQL: string;
  결과행수: number;
  요약: string;
};

export function QueryHistory({
  history,
  onClear,
}: {
  history: HistoryEntry[];
  onClear: () => void;
}) {
  if (history.length === 0) {
    return <p className="text-sm text-zinc-500">아직 질의 기록이 없습니다. &apos;자연어 질의&apos; 탭에서 질문을 해보세요.</p>;
  }

  return (
    <div className="space-y-4">
      <DataTable columns={["질문", "SQL", "결과행수", "요약"]} rows={history} />
      <button onClick={onClear} className="rounded border border-black/15 dark:border-white/20 text-sm px-4 py-2">
        히스토리 초기화
      </button>
    </div>
  );
}
