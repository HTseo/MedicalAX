"use client";

import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { api } from "@/lib/api";
import {
  SCALER_LABEL_KR,
  SCALER_TYPES,
  TARGET_CANDIDATES,
  TARGET_LABEL_KR,
  type ScalerType,
  type TargetColumn,
} from "@/lib/types";
import { useMlConfig } from "@/store/mlConfig";

export function VariableSelectionForm() {
  const { data: options, isLoading } = useQuery({ queryKey: ["training-options"], queryFn: api.trainingOptions });
  const {
    target,
    featureGroups,
    demographicColumns,
    scaler,
    testSplit,
    setTarget,
    setFeatureGroups,
    setDemographicColumns,
    setScaler,
    setTestSplit,
  } = useMlConfig();

  // Y로 선택된 컬럼이 실수로 X(인구통계)에 남아있으면 자동 제거
  useEffect(() => {
    if (demographicColumns.includes(target)) {
      setDemographicColumns(demographicColumns.filter((c) => c !== target));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target]);

  if (isLoading || !options) return <p className="text-sm text-zinc-500">불러오는 중...</p>;

  function toggleAudioGroup(key: string) {
    setFeatureGroups(
      featureGroups.includes(key) ? featureGroups.filter((k) => k !== key) : [...featureGroups, key]
    );
  }

  function toggleDemographic(col: string) {
    if (col === target) return; // Y로 선택된 컬럼은 토글 불가
    setDemographicColumns(
      demographicColumns.includes(col) ? demographicColumns.filter((c) => c !== col) : [...demographicColumns, col]
    );
  }

  const totalColumns =
    options.feature_groups.audio
      .filter((g) => featureGroups.includes(g.key))
      .reduce((sum, g) => sum + g.column_count, 0) + demographicColumns.length;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-sm font-semibold mb-2">Y (타깃 변수)</h2>
        <select
          className="rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
          value={target}
          onChange={(e) => setTarget(e.target.value as TargetColumn)}
        >
          {TARGET_CANDIDATES.map((t) => (
            <option key={t} value={t}>
              {TARGET_LABEL_KR[t]}
            </option>
          ))}
        </select>
      </div>

      <div>
        <h2 className="text-sm font-semibold mb-2">X (음성 특징 그룹) — 9종 중 선택</h2>
        <div className="grid grid-cols-3 gap-2">
          {options.feature_groups.audio.map((g) => (
            <label key={g.key} className="flex items-center gap-2 text-sm rounded border border-black/10 dark:border-white/15 p-2">
              <input
                type="checkbox"
                checked={featureGroups.includes(g.key)}
                onChange={() => toggleAudioGroup(g.key)}
              />
              {g.label} <span className="text-xs text-zinc-400">({g.column_count})</span>
            </label>
          ))}
        </div>
      </div>

      <div>
        <h2 className="text-sm font-semibold mb-2">X (인구통계 정보)</h2>
        <div className="grid grid-cols-4 gap-2">
          {options.feature_groups.demographic.map((col) => {
            const isTarget = col === target;
            return (
              <label
                key={col}
                className={`flex items-center gap-2 text-sm rounded border border-black/10 dark:border-white/15 p-2 ${
                  isTarget ? "opacity-50" : ""
                }`}
              >
                <input
                  type="checkbox"
                  checked={demographicColumns.includes(col)}
                  disabled={isTarget}
                  onChange={() => toggleDemographic(col)}
                />
                {col}
                {isTarget && <span className="text-xs text-amber-600">(Y로 선택되어 자동 제외됨)</span>}
              </label>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-6">
        <div>
          <h2 className="text-sm font-semibold mb-2">전처리 (스케일러)</h2>
          <select
            className="rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
            value={scaler}
            onChange={(e) => setScaler(e.target.value as ScalerType)}
          >
            {SCALER_TYPES.map((s) => (
              <option key={s} value={s}>
                {SCALER_LABEL_KR[s]}
              </option>
            ))}
          </select>
        </div>
        <div>
          <h2 className="text-sm font-semibold mb-2">테스트 데이터 비율: {(testSplit * 100).toFixed(0)}%</h2>
          <input
            type="range"
            min={0.1}
            max={0.4}
            step={0.05}
            value={testSplit}
            onChange={(e) => setTestSplit(Number(e.target.value))}
            className="w-full"
          />
        </div>
      </div>

      <div className="rounded border border-black/10 dark:border-white/15 p-3 text-sm text-zinc-500">
        선택된 총 특징 수: <span className="font-medium text-zinc-800 dark:text-zinc-200">{totalColumns}개</span>
      </div>

      <Link href="/train" className="inline-block text-sm text-blue-600 underline">
        다음 단계: 알고리즘 선택 & 학습 →
      </Link>
    </div>
  );
}
