"use client";

import { TEXT2SQL_CATEGORIES, TEXT2SQL_EXAMPLES } from "@/lib/text2sqlExamples";

export function CategorizedExamples({ onUseQuestion }: { onUseQuestion: (question: string) => void }) {
  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        Text-to-SQL 질의를 5개 카테고리(각 5문항, 총 25문항)로 정리했습니다. 실제 데이터(76명) 기준 예시
        답변을 함께 확인하고, &apos;이 질문 사용&apos;을 누르면 자연어 질의 탭으로 이동해 바로 실행할 수 있습니다.
      </p>
      {TEXT2SQL_CATEGORIES.map((category) => (
        <details key={category} className="rounded border border-black/10 dark:border-white/15 p-3" open>
          <summary className="cursor-pointer text-sm font-semibold">{category}</summary>
          <ul className="mt-3 space-y-3">
            {TEXT2SQL_EXAMPLES.filter((e) => e.category === category).map((e) => (
              <li key={e.question} className="rounded bg-zinc-50 dark:bg-zinc-800/50 p-3 text-sm space-y-1">
                <div className="flex items-start justify-between gap-3">
                  <p className="font-medium">{e.question}</p>
                  <button
                    onClick={() => onUseQuestion(e.question)}
                    className="shrink-0 rounded border border-black/15 dark:border-white/20 px-2 py-1 text-xs hover:bg-zinc-100 dark:hover:bg-zinc-700"
                  >
                    이 질문 사용
                  </button>
                </div>
                <p className="text-zinc-500 dark:text-zinc-400">예상 답변 예시: {e.sampleAnswer}</p>
              </li>
            ))}
          </ul>
        </details>
      ))}
    </div>
  );
}
