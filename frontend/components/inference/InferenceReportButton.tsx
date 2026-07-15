"use client";

import { useMutation } from "@tanstack/react-query";
import { api } from "@/lib/api";
import type { InferenceReportRequest } from "@/lib/types";

export function InferenceReportButton({ payload, enabled }: { payload: InferenceReportRequest; enabled: boolean }) {
  const mutation = useMutation({
    mutationFn: () => api.inferenceReport(payload),
    onSuccess: (blob) => {
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `inference_report_${payload.mode}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    },
  });

  return (
    <div>
      <button
        onClick={() => mutation.mutate()}
        disabled={!enabled || mutation.isPending}
        className="rounded border border-black/15 dark:border-white/20 text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "리포트 생성 중..." : "📄 PDF 리포트 다운로드"}
      </button>
      {mutation.isError && <p className="text-red-600 text-sm mt-1">{(mutation.error as Error).message}</p>}
    </div>
  );
}
