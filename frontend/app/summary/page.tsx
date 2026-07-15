"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { MetricCard } from "@/components/MetricCard";
import { SimpleBarChart } from "@/components/charts/SimpleBarChart";
import { HistogramChart } from "@/components/charts/HistogramChart";

export default function SummaryPage() {
  const { data: summary, isLoading } = useQuery({
    queryKey: ["dataset-summary"],
    queryFn: api.datasetSummary,
  });
  const { data: split } = useQuery({ queryKey: ["dataset-split"], queryFn: api.datasetSplit });

  if (isLoading) return <p>불러오는 중...</p>;
  if (!summary?.available) {
    return (
      <p className="text-amber-600">
        특징 데이터 없음. 사이드바에서 &apos;특징 추출&apos;을 실행하세요.
      </p>
    );
  }

  const classData = Object.entries(summary.class_distribution).map(([label, value]) => ({ label, value }));
  const genderData = Object.entries(summary.gender_distribution).map(([label, value]) => ({ label, value }));
  const comorbidityData = Object.entries(summary.comorbidity_distribution).map(([label, value]) => ({ label, value }));

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">데이터셋 요약</h1>

      <div className="grid grid-cols-3 gap-4">
        <MetricCard label="전체 참여자 (특징 추출 완료)" value={summary.participant_count} />
        <MetricCard label="특징 수" value={summary.feature_count} />
        <MetricCard label="클래스 수" value={summary.class_count} />
      </div>

      <div className="grid grid-cols-2 gap-6">
        <div>
          <h2 className="text-sm font-semibold mb-2">클래스 분포</h2>
          <SimpleBarChart data={classData} color="#2ecc71" angledLabels />
        </div>
        <div>
          <h2 className="text-sm font-semibold mb-2">나이 분포</h2>
          <HistogramChart bins={summary.age_histogram.bins} counts={summary.age_histogram.counts} />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-6">
        <div>
          <h2 className="text-sm font-semibold mb-2">성별 분포</h2>
          <SimpleBarChart data={genderData} color="#3498db" />
        </div>
        <div>
          <h2 className="text-sm font-semibold mb-2">기저질환 분포</h2>
          <SimpleBarChart data={comorbidityData} color="#9b59b6" />
        </div>
      </div>

      {split?.available && (
        <div>
          <h2 className="text-sm font-semibold mb-2">학습/테스트 분할</h2>
          <div className="grid grid-cols-2 gap-4">
            <MetricCard label="학습 데이터" value={`${split.train_count}명`} />
            <MetricCard label="테스트 데이터" value={`${split.test_count}명`} />
          </div>
        </div>
      )}
    </div>
  );
}
