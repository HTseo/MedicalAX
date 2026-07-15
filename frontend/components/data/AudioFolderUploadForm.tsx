"use client";

import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";

type DirInputProps = React.InputHTMLAttributes<HTMLInputElement> & {
  webkitdirectory?: string;
  directory?: string;
};

export function AudioFolderUploadForm() {
  const queryClient = useQueryClient();
  const [files, setFiles] = useState<File[]>([]);

  const mutation = useMutation({
    mutationFn: () => api.uploadAudioFolder(files),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["data-status"] });
      setFiles([]);
    },
  });

  const dirInputProps: DirInputProps = {
    type: "file",
    webkitdirectory: "",
    directory: "",
    multiple: true,
    onChange: (e) => setFiles(Array.from(e.target.files ?? [])),
    className: "text-sm",
  };

  const participantFolders = new Set(
    files.map((f) => {
      const parts = (f.webkitRelativePath || f.name).split("/");
      return parts.length >= 2 ? parts[parts.length - 2] : null;
    })
  ).size;

  return (
    <div className="space-y-3">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        참여자 ID로 이름 붙인 하위 폴더들(각 폴더 안에 breathing-deep.wav 등 wav 파일)을 담은 상위 폴더를 선택하세요.
        폴더 이름이 참여자 ID와 일치해야 메타데이터와 연결됩니다.
      </p>
      <input {...dirInputProps} />
      {files.length > 0 && (
        <p className="text-sm text-zinc-500">선택된 파일 {files.length}개 · 참여자 폴더 {participantFolders}개</p>
      )}
      <button
        onClick={() => mutation.mutate()}
        disabled={mutation.isPending || files.length === 0}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50 block"
      >
        {mutation.isPending ? "업로드 중..." : "업로드"}
      </button>

      {mutation.isSuccess && (
        <p className="text-sm text-green-600">
          {mutation.data.files_saved}개 파일 저장 ({mutation.data.participants_touched.length}명 참여자
          {mutation.data.files_skipped > 0 && `, ${mutation.data.files_skipped}개 무시됨`})
        </p>
      )}
      {mutation.isError && <p className="text-sm text-red-600">{(mutation.error as Error).message}</p>}
    </div>
  );
}
