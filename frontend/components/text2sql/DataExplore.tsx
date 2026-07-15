"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { DataTable } from "@/components/DataTable";

export function DataExplore() {
  const { data, isLoading } = useQuery({ queryKey: ["text2sql-explore"], queryFn: api.text2sqlExplore });

  if (isLoading) return <p>불러오는 중...</p>;
  if (!data) return null;

  const countryColumns = data.country_distribution.length ? Object.keys(data.country_distribution[0]) : [];
  const previewColumns = data.preview.length ? Object.keys(data.preview[0]) : [];

  return (
    <div className="space-y-6">
      <p className="text-xs text-zinc-500 dark:text-zinc-400">
        클래스/나이/기저질환 분포 등 인구통계 요약은 &apos;2. 데이터 요약&apos; 탭에서 확인하세요. 여기서는 DB(covid_audio.db)에서만
        볼 수 있는 정보를 보여줍니다.
      </p>

      <div>
        <h3 className="text-sm font-semibold mb-2">국가별 분포</h3>
        <DataTable columns={countryColumns} rows={data.country_distribution as unknown as Record<string, unknown>[]} />
      </div>

      <div>
        <h3 className="text-sm font-semibold mb-2">전체 데이터 미리보기 (상위 20행)</h3>
        <DataTable columns={previewColumns} rows={data.preview as unknown as Record<string, unknown>[]} />
      </div>
    </div>
  );
}
