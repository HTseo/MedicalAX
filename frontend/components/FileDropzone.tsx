"use client";

export function FileDropzone({
  label,
  file,
  onChange,
}: {
  label: string;
  file: File | null;
  onChange: (file: File | null) => void;
}) {
  return (
    <div className="rounded border border-black/15 dark:border-white/20 p-2">
      <label className="block text-xs text-zinc-500 dark:text-zinc-400 mb-1">{label}.wav</label>
      <input
        type="file"
        accept="audio/wav,.wav"
        onChange={(e) => onChange(e.target.files?.[0] ?? null)}
        className="text-xs w-full"
      />
      {file && <p className="text-xs text-green-600 mt-1 truncate">{file.name}</p>}
    </div>
  );
}
