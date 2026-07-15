"use client";

import { Line, LineChart, ResponsiveContainer, XAxis, YAxis } from "recharts";

export function WaveformChart({ samples, sr }: { samples: number[]; sr: number }) {
  const secondsPerSample = samples.length > 0 ? 1 / (sr / (samples.length || 1)) : 0;
  const data = samples.map((v, i) => ({ t: Number((i * secondsPerSample).toFixed(2)), v }));
  return (
    <ResponsiveContainer width="100%" height={120}>
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
        <XAxis dataKey="t" tick={{ fontSize: 10 }} />
        <YAxis domain={[-1, 1]} hide />
        <Line type="monotone" dataKey="v" stroke="#3498db" dot={false} strokeWidth={1} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
