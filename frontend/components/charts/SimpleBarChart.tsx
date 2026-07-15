"use client";

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export function SimpleBarChart({
  data,
  color = "#3498db",
  horizontal = false,
  angledLabels = false,
}: {
  data: { label: string; value: number }[];
  color?: string;
  horizontal?: boolean;
  angledLabels?: boolean;
}) {
  return (
    <ResponsiveContainer width="100%" height={angledLabels ? 320 : 280}>
      <BarChart
        data={data}
        layout={horizontal ? "vertical" : "horizontal"}
        margin={{ top: 8, right: 16, bottom: angledLabels ? 70 : 8, left: 8 }}
      >
        <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
        {horizontal ? (
          <>
            <XAxis type="number" allowDecimals={false} />
            <YAxis type="category" dataKey="label" width={140} />
          </>
        ) : (
          <>
            <XAxis
              dataKey="label"
              interval={0}
              angle={angledLabels ? -30 : 0}
              textAnchor={angledLabels ? "end" : "middle"}
              height={angledLabels ? 70 : 30}
            />
            <YAxis allowDecimals={false} />
          </>
        )}
        <Tooltip />
        <Bar dataKey="value" fill={color} radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
