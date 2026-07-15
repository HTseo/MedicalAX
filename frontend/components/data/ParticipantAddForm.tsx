"use client";

import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { AUDIO_TYPES } from "@/lib/types";
import { FileDropzone } from "@/components/FileDropzone";

const COVID_STATUS_OPTIONS = [
  { value: "healthy", label: "건강 (healthy)" },
  { value: "resp_illness_not_identified", label: "호흡기 질환 미확인" },
  { value: "no_resp_illness_exposed", label: "호흡기 질환 없음 (노출됨)" },
];

export function ParticipantAddForm() {
  const queryClient = useQueryClient();
  const [participantId, setParticipantId] = useState("");
  const [age, setAge] = useState(30);
  const [gender, setGender] = useState<"남성" | "여성">("남성");
  const [covidStatus, setCovidStatus] = useState("healthy");
  const [diabetes, setDiabetes] = useState(false);
  const [asthma, setAsthma] = useState(false);
  const [smoker, setSmoker] = useState(false);
  const [hypertension, setHypertension] = useState(false);
  const [fever, setFever] = useState(false);
  const [files, setFiles] = useState<Partial<Record<string, File>>>({});

  const hasAnyFile = Object.values(files).some(Boolean);

  const mutation = useMutation({
    mutationFn: () =>
      api.addParticipant(
        { participantId, age, gender, covidStatus, diabetes, asthma, smoker, hypertension, fever },
        files
      ),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["data-status"] });
      setFiles({});
      setParticipantId("");
    },
  });

  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500 dark:text-zinc-400">
        참여자 1명의 정보와 음성 파일을 함께 추가합니다. 최소 1개 이상의 음성 파일이 필요합니다.
      </p>

      <div className="grid grid-cols-3 gap-4">
        <div className="space-y-2">
          <label className="block text-xs text-zinc-500">참여자 ID (비우면 자동 생성)</label>
          <input
            type="text"
            value={participantId}
            onChange={(e) => setParticipantId(e.target.value)}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          />
          <label className="block text-xs text-zinc-500">나이</label>
          <input
            type="number"
            min={1}
            max={120}
            value={age}
            onChange={(e) => setAge(Number(e.target.value))}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          />
          <label className="block text-xs text-zinc-500">성별</label>
          <select
            value={gender}
            onChange={(e) => setGender(e.target.value as "남성" | "여성")}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          >
            <option>남성</option>
            <option>여성</option>
          </select>
        </div>
        <div className="space-y-2">
          <label className="block text-xs text-zinc-500">COVID 상태</label>
          <select
            value={covidStatus}
            onChange={(e) => setCovidStatus(e.target.value)}
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          >
            {COVID_STATUS_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>
        <div className="space-y-1 text-sm">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={diabetes} onChange={(e) => setDiabetes(e.target.checked)} /> 당뇨
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={asthma} onChange={(e) => setAsthma(e.target.checked)} /> 천식
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={smoker} onChange={(e) => setSmoker(e.target.checked)} /> 흡연
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={hypertension} onChange={(e) => setHypertension(e.target.checked)} /> 고혈압
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={fever} onChange={(e) => setFever(e.target.checked)} /> 발열
          </label>
        </div>
      </div>

      <h3 className="text-sm font-semibold pt-2">음성 파일 (9종 중 선택)</h3>
      <div className="grid grid-cols-3 gap-3">
        {AUDIO_TYPES.map((type) => (
          <FileDropzone
            key={type}
            label={type}
            file={files[type] ?? null}
            onChange={(f) => setFiles((prev) => ({ ...prev, [type]: f ?? undefined }))}
          />
        ))}
      </div>

      <button
        onClick={() => mutation.mutate()}
        disabled={mutation.isPending || !hasAnyFile}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "추가 중..." : "참여자 추가"}
      </button>
      {!hasAnyFile && !mutation.isSuccess && <p className="text-amber-600 text-sm">최소 1개 이상의 음성 파일을 업로드하세요.</p>}

      {mutation.isSuccess && (
        <p className="text-sm text-green-600">
          참여자 &apos;{mutation.data.participant_id}&apos; 추가됨 (음성 파일 {mutation.data.audio_files_saved}개 저장)
        </p>
      )}
      {mutation.isError && <p className="text-sm text-red-600">{(mutation.error as Error).message}</p>}
    </div>
  );
}
