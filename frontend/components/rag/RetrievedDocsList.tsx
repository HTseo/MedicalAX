import type { RagDocument } from "@/lib/types";

export function RetrievedDocsList({ docs }: { docs: RagDocument[] }) {
  if (docs.length === 0) return null;

  return (
    <div className="space-y-2">
      <p className="text-sm font-medium">검색된 근거 문서 ({docs.length}개)</p>
      <ul className="space-y-2">
        {docs.map((d, i) => (
          <li key={d.id} className="rounded border border-black/10 dark:border-white/15 p-3 text-sm">
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-medium text-blue-600">
                [{i + 1}] {d.category}
              </span>
              <span className="text-xs text-zinc-400">유사도 {d.score.toFixed(3)}</span>
            </div>
            <p className="text-zinc-600 dark:text-zinc-300">{d.text}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}
