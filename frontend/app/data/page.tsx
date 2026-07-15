"use client";

import { useState } from "react";
import { DataStatusPanel } from "@/components/data/DataStatusPanel";
import { MetadataUploadForm } from "@/components/data/MetadataUploadForm";
import { ParticipantAddForm } from "@/components/data/ParticipantAddForm";
import { AudioFolderUploadForm } from "@/components/data/AudioFolderUploadForm";

type SubTab = "participant" | "metadata" | "folder";

export default function DataPage() {
  const [tab, setTab] = useState<SubTab>("participant");

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">훈련 데이터 추가</h1>
      <DataStatusPanel />

      <div className="flex gap-2 border-b border-black/10 dark:border-white/15">
        {[
          { key: "participant" as const, label: "참여자 1명 추가 (정보+음성)" },
          { key: "metadata" as const, label: "메타데이터 일괄 업로드 (Excel/CSV)" },
          { key: "folder" as const, label: "음성 폴더 일괄 업로드" },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`px-4 py-2 text-sm ${
              tab === t.key ? "border-b-2 border-blue-600 font-medium" : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "participant" && <ParticipantAddForm />}
      {tab === "metadata" && <MetadataUploadForm />}
      {tab === "folder" && <AudioFolderUploadForm />}

      <p className="text-xs text-zinc-500 dark:text-zinc-400 pt-4 border-t border-black/10 dark:border-white/15">
        데이터를 추가한 후에는 사이드바에서 파이프라인을 실행해야 새 데이터가 반영됩니다: 모델 학습에 반영하려면 &apos;특징 추출&apos; → &apos;모델 학습&apos;을 순서대로,
        Text-to-SQL에 반영하려면 &apos;DB 재구축&apos;을 (둘은 서로 독립적이며 필요한 것만 실행하면 됩니다).
      </p>
    </div>
  );
}
