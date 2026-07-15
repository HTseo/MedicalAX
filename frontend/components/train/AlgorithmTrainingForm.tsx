"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { ALGORITHMS, ALGORITHM_LABEL_KR, TARGET_LABEL_KR, type Algorithm } from "@/lib/types";
import { useMlConfig } from "@/store/mlConfig";

export function AlgorithmTrainingForm() {
  const queryClient = useQueryClient();
  const { target, featureGroups, demographicColumns, scaler, testSplit, algorithms, setAlgorithms } = useMlConfig();
  const [jobId, setJobId] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: () =>
      api.trainingRun({
        target_column: target,
        feature_groups: [...featureGroups, ...demographicColumns],
        scaler,
        test_size: testSplit,
        algorithms,
      }),
    onSuccess: (data) => setJobId(data.job_id),
  });

  const { data: status } = useQuery({
    queryKey: ["pipeline-status", jobId],
    queryFn: () => api.pipelineStatus(jobId as string),
    enabled: !!jobId,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 2000 : false),
  });

  useEffect(() => {
    if (status?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["models-comparison"] });
      queryClient.invalidateQueries({ queryKey: ["models-list"] });
      queryClient.invalidateQueries({ queryKey: ["model-metadata"] });
      queryClient.invalidateQueries({ queryKey: ["dataset-split"] });
      queryClient.invalidateQueries({ queryKey: ["rag-corpus-stats"] });
    }
  }, [status?.status, queryClient]);

  function toggleAlgorithm(a: Algorithm) {
    setAlgorithms(algorithms.includes(a) ? algorithms.filter((x) => x !== a) : [...algorithms, a]);
  }

  const isRunning = mutation.isPending || status?.status === "running";

  return (
    <div className="space-y-6">
      <div className="rounded border border-black/10 dark:border-white/15 p-3 text-sm space-y-1">
        <p>
          <span className="text-zinc-500">Y (타깃): </span>
          {TARGET_LABEL_KR[target]}
        </p>
        <p>
          <span className="text-zinc-500">X (특징 그룹): </span>
          {featureGroups.length + demographicColumns.length}개 그룹 선택됨
        </p>
        <p>
          <span className="text-zinc-500">전처리: </span>
          {scaler} / 테스트 비율 {(testSplit * 100).toFixed(0)}%
        </p>
        <Link href="/variables" className="text-blue-600 underline text-xs">
          변수 선택 수정하기
        </Link>
      </div>

      <div>
        <h2 className="text-sm font-semibold mb-2">알고리즘 선택 (여러 개 선택 가능)</h2>
        <div className="grid grid-cols-3 gap-2">
          {ALGORITHMS.map((a) => (
            <label key={a} className="flex items-center gap-2 text-sm rounded border border-black/10 dark:border-white/15 p-2">
              <input type="checkbox" checked={algorithms.includes(a)} onChange={() => toggleAlgorithm(a)} />
              {ALGORITHM_LABEL_KR[a]}
            </label>
          ))}
        </div>
      </div>

      <button
        onClick={() => mutation.mutate()}
        disabled={isRunning || algorithms.length === 0}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {isRunning ? "학습 중..." : "학습 시작"}
      </button>
      {algorithms.length === 0 && <p className="text-amber-600 text-sm">최소 1개 이상의 알고리즘을 선택하세요.</p>}
      {mutation.isError && <p className="text-red-600 text-sm">{(mutation.error as Error).message}</p>}

      {status?.status === "done" && (
        <div className="space-y-2">
          <p className="text-green-600 text-sm">학습 완료!</p>
          <pre className="text-xs bg-zinc-100 dark:bg-zinc-800 rounded p-3 overflow-x-auto whitespace-pre-wrap">
            {status.stdout_tail}
          </pre>
          <div className="flex gap-4 text-sm">
            <Link href="/models" className="text-blue-600 underline">
              모델 평가 보기 →
            </Link>
            <Link href="/final-model" className="text-blue-600 underline">
              최종모델 선택 →
            </Link>
          </div>
        </div>
      )}
      {status?.status === "error" && (
        <div className="space-y-2">
          <p className="text-red-600 text-sm">학습 중 오류가 발생했습니다.</p>
          <pre className="text-xs bg-red-50 dark:bg-red-950/40 rounded p-3 overflow-x-auto whitespace-pre-wrap">
            {status.stdout_tail}
          </pre>
        </div>
      )}
    </div>
  );
}
