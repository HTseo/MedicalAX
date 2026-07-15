"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { MetricCard } from "@/components/MetricCard";

export function DataStatusPanel() {
  const { data, isLoading } = useQuery({ queryKey: ["data-status"], queryFn: api.dataStatus });

  if (isLoading || !data) return <p className="text-sm text-zinc-500">불러오는 중...</p>;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-4">
        <MetricCard label="메타데이터 참여자 수 (원본 CSV 기준)" value={data.participant_count} />
        <MetricCard label="음성 폴더 수" value={data.audio_folder_count} />
      </div>
      {data.missing_audio_count > 0 && (
        <p className="text-sm text-amber-600">
          음성 파일이 없는 참여자 {data.missing_audio_count}명 (예: {data.missing_audio_sample.join(", ")}) — 특징 추출 시 제외됩니다.
        </p>
      )}
      {data.orphaned_audio_count > 0 && (
        <p className="text-sm text-amber-600">
          메타데이터가 없는 음성 폴더 {data.orphaned_audio_count}개 (예: {data.orphaned_audio_sample.join(", ")}) — 메타데이터를 추가해야 학습에 반영됩니다.
        </p>
      )}
      {data.missing_audio_count === 0 && data.orphaned_audio_count === 0 && (
        <p className="text-sm text-green-600">메타데이터와 음성 폴더가 모두 일치합니다.</p>
      )}
      <p className="text-xs text-zinc-400">
        참고: 여기 수치는 원본 데이터 기준입니다. &apos;2. 데이터 요약&apos; 탭의 참여자 수는 마지막 특징 추출 시점 기준이라 데이터 추가 직후에는 서로 다를 수 있습니다.
      </p>
    </div>
  );
}
