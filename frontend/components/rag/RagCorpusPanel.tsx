"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

export function RagCorpusPanel() {
  const { data } = useQuery({ queryKey: ["rag-corpus-stats"], queryFn: api.ragCorpusStats });

  if (!data) return null;

  return (
    <div className="text-xs text-zinc-500 dark:text-zinc-400">
      검색 인덱스: 총 {data.total_documents}개 문서 (
      {Object.entries(data.by_category)
        .map(([cat, n]) => `${cat} ${n}`)
        .join(", ")}
      )
    </div>
  );
}
