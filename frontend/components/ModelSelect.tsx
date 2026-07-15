"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

export function ModelSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const { data: modelList } = useQuery({ queryKey: ["models-list"], queryFn: api.modelsList });

  return (
    <select
      className="rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
      value={value}
      onChange={(e) => onChange(e.target.value)}
    >
      {modelList?.map((m) => (
        <option key={m.name} value={m.name}>
          {m.name}
        </option>
      ))}
    </select>
  );
}
