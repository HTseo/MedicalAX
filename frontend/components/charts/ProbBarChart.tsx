"use client";

import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis, LabelList } from "recharts";
import type { ProbabilityMap } from "@/lib/types";

export function ProbBarChart({ probabilities, predictedLabel }: { probabilities: ProbabilityMap; predictedLabel: string }) {
  const data = Object.entries(probabilities)
    .map(([label, value]) => ({ label, value }))
    .sort((a, b) => b.value - a.value);

  return (
    <ResponsiveContainer width="100%" height={160}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: 40, bottom: 8, left: 8 }}>
        <XAxis type="number" domain={[0, 1]} hide />
        <YAxis type="category" dataKey="label" width={230} tick={{ fontSize: 12 }} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} />
        <Bar dataKey="value" radius={[0, 3, 3, 0]}>
          {data.map((entry) => (
            <Cell key={entry.label} fill={entry.label === predictedLabel ? "#2ecc71" : "#bdc3c7"} />
          ))}
          <LabelList
            dataKey="value"
            position="right"
            formatter={(v: unknown) => (typeof v === "number" ? v.toFixed(3) : String(v ?? ""))}
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
