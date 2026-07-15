"use client";

import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";

const TEMPLATE_CSV =
  "id,age,gender,covid_status,diabetes,asthma,smoker,hypertension,fever\n" +
  ",34,male,healthy,0,0,0,0,0\n" +
  ",29,female,resp_illness_not_identified,0,1,0,0,1\n";

function downloadTemplate() {
  const blob = new Blob(["﻿" + TEMPLATE_CSV], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "참여자_메타데이터_템플릿.csv";
  a.click();
  URL.revokeObjectURL(url);
}

export function MetadataUploadForm() {
  const [file, setFile] = useState<File | null>(null);
  const queryClient = useQueryClient();

  const mutation = useMutation({
    mutationFn: () => api.uploadMetadata(file as File),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["data-status"] });
      setFile(null);
    },
  });

  return (
    <div className="space-y-3">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        참여자 메타데이터를 CSV 또는 Excel 파일로 일괄 추가합니다. 필수 컬럼: age, gender, covid_status (id는 비우면 자동 생성).
      </p>
      <button onClick={downloadTemplate} className="text-sm underline text-blue-600">
        템플릿 다운로드 (CSV)
      </button>
      <div className="flex items-center gap-3">
        <input
          type="file"
          accept=".csv,.xlsx,.xls"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="text-sm"
        />
        <button
          onClick={() => mutation.mutate()}
          disabled={!file || mutation.isPending}
          className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
        >
          {mutation.isPending ? "업로드 중..." : "업로드"}
        </button>
      </div>
      {mutation.isSuccess && (
        <p className="text-sm text-green-600">
          {mutation.data.added}명 추가됨: {mutation.data.ids.join(", ")}
        </p>
      )}
      {mutation.isError && <p className="text-sm text-red-600">{(mutation.error as Error).message}</p>}
    </div>
  );
}
