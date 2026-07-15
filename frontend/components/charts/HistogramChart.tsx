"use client";

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export function HistogramChart({ bins, counts, color = "#3498db" }: { bins: number[]; counts: number[]; color?: string }) {
  const data = counts.map((count, i) => ({
    label: `${bins[i].toFixed(0)}-${bins[i + 1].toFixed(0)}`,
    value: count,
  }));

  return (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
        <XAxis dataKey="label" fontSize={11} interval={1} />
        <YAxis allowDecimals={false} />
        <Tooltip />
        <Bar dataKey="value" fill={color} radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
