"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { LLM_PROVIDERS } from "@/lib/types";
import { useLlmSettings } from "@/store/llmSettings";

const NAV_SECTIONS = [
  {
    id: "app1" as const,
    title: "App 1 · ML 알고리즘 개발",
    items: [
      { href: "/data", label: "1. 데이터 추가" },
      { href: "/summary", label: "2. 데이터 요약" },
      { href: "/variables", label: "3. 변수 선택 (X/Y)" },
      { href: "/train", label: "4. 알고리즘 선택 & 학습" },
      { href: "/models", label: "5. 모델 평가" },
      { href: "/final-model", label: "6. 최종모델 선택" },
    ],
  },
  {
    id: "app2" as const,
    title: "App 2 · 추론",
    items: [{ href: "/inference", label: "추론 (Inference)" }],
  },
  {
    id: "app3" as const,
    title: "App 3 · 질의응답",
    items: [
      { href: "/text2sql", label: "Text-to-SQL" },
      { href: "/rag", label: "RAG 질의" },
    ],
  },
];

type AppId = (typeof NAV_SECTIONS)[number]["id"];

function sectionOf(pathname: string): AppId | null {
  return NAV_SECTIONS.find((s) => s.items.some((i) => i.href === pathname))?.id ?? null;
}

export function Sidebar() {
  const pathname = usePathname();
  const activeApp = sectionOf(pathname);
  const queryClient = useQueryClient();
  const { provider, apiKey, connected, setProvider, setApiKey, setConnected } = useLlmSettings();
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);

  const { data: modelList } = useQuery({ queryKey: ["models-list"], queryFn: api.modelsList });

  const [extractJobId, setExtractJobId] = useState<string | null>(null);
  const [trainJobId, setTrainJobId] = useState<string | null>(null);
  const [buildDbJobId, setBuildDbJobId] = useState<string | null>(null);

  const extractMutation = useMutation({
    mutationFn: api.pipelineExtractFeatures,
    onSuccess: (data) => setExtractJobId(data.job_id),
  });
  const trainMutation = useMutation({
    mutationFn: api.pipelineTrain,
    onSuccess: (data) => setTrainJobId(data.job_id),
  });
  const buildDbMutation = useMutation({
    mutationFn: api.pipelineBuildDb,
    onSuccess: (data) => setBuildDbJobId(data.job_id),
  });

  const { data: extractStatus } = useQuery({
    queryKey: ["pipeline-status", extractJobId],
    queryFn: () => api.pipelineStatus(extractJobId as string),
    enabled: !!extractJobId,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 2000 : false),
  });

  const { data: trainStatus } = useQuery({
    queryKey: ["pipeline-status", trainJobId],
    queryFn: () => api.pipelineStatus(trainJobId as string),
    enabled: !!trainJobId,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 2000 : false),
  });

  const { data: buildDbStatus } = useQuery({
    queryKey: ["pipeline-status", buildDbJobId],
    queryFn: () => api.pipelineStatus(buildDbJobId as string),
    enabled: !!buildDbJobId,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 2000 : false),
  });

  useEffect(() => {
    if (extractStatus?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["dataset-summary"] });
      queryClient.invalidateQueries({ queryKey: ["dataset-split"] });
      queryClient.invalidateQueries({ queryKey: ["data-status"] });
      queryClient.invalidateQueries({ queryKey: ["rag-corpus-stats"] });
      queryClient.invalidateQueries({ queryKey: ["training-options"] });
    }
  }, [extractStatus?.status, queryClient]);

  useEffect(() => {
    if (trainStatus?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["models-comparison"] });
      queryClient.invalidateQueries({ queryKey: ["models-list"] });
      queryClient.invalidateQueries({ queryKey: ["model-metadata"] });
      queryClient.invalidateQueries({ queryKey: ["rag-corpus-stats"] });
    }
  }, [trainStatus?.status, queryClient]);

  useEffect(() => {
    if (buildDbStatus?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["text2sql-explore"] });
      queryClient.invalidateQueries({ queryKey: ["text2sql-schema"] });
    }
  }, [buildDbStatus?.status, queryClient]);

  async function handleConnectionTest() {
    if (!apiKey) {
      setConnectError("API Key를 입력하세요");
      return;
    }
    setConnecting(true);
    setConnectError(null);
    try {
      const res = await api.text2sqlConnectionTest(provider, apiKey);
      setConnected(res.connected);
      if (!res.connected) setConnectError(res.error || "연결 실패");
    } catch (e) {
      setConnected(false);
      setConnectError(e instanceof Error ? e.message : "연결 실패");
    } finally {
      setConnecting(false);
    }
  }

  return (
    <aside className="w-72 shrink-0 border-r border-black/10 dark:border-white/15 p-4 flex flex-col gap-6 overflow-y-auto">
      <div>
        <h1 className="text-lg font-semibold">COVID-19 음성 분류</h1>
        <p className="text-xs text-zinc-500 dark:text-zinc-400">ML 모델 개발 | 추론 | 질의응답</p>
      </div>

      <div className="flex flex-col gap-4">
        {NAV_SECTIONS.map((section) => (
          <div key={section.id}>
            <h2 className="text-xs uppercase tracking-wide text-zinc-400 px-1 mb-1">{section.title}</h2>
            <nav className="flex flex-col gap-1">
              {section.items.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`rounded px-3 py-2 text-sm ${
                    pathname === item.href
                      ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-black"
                      : "hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  }`}
                >
                  {item.label}
                </Link>
              ))}
            </nav>
          </div>
        ))}
      </div>

      {activeApp === "app3" && (
        <div className="border-t border-black/10 dark:border-white/15 pt-4">
          <h2 className="text-sm font-semibold mb-2">LLM 설정 (Text-to-SQL/RAG)</h2>
          <select
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm mb-2"
            value={provider}
            onChange={(e) => setProvider(e.target.value as (typeof LLM_PROVIDERS)[number])}
          >
            {LLM_PROVIDERS.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
          <input
            type="password"
            placeholder="Groq API Key"
            className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm mb-2"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
          />
          <button
            onClick={handleConnectionTest}
            disabled={connecting}
            className="w-full rounded bg-blue-600 text-white text-sm py-1.5 disabled:opacity-50"
          >
            {connecting ? "확인 중..." : "연결 확인"}
          </button>
          {connected && <p className="text-xs text-green-600 mt-1">연결됨: {provider}</p>}
          {!connected && connectError && <p className="text-xs text-red-600 mt-1">{connectError}</p>}
          {!connected && !connectError && <p className="text-xs text-amber-600 mt-1">LLM 미연결</p>}

          <p className="text-xs text-zinc-500 mt-4 mb-1.5">
            Text-to-SQL/RAG용 DB (원본 CSV만 있으면 언제든 독립적으로 실행 가능)
          </p>
          <button
            onClick={() => buildDbMutation.mutate()}
            disabled={buildDbMutation.isPending || buildDbStatus?.status === "running"}
            className="w-full rounded border border-black/15 dark:border-white/20 text-sm py-1.5 disabled:opacity-50"
          >
            {buildDbMutation.isPending || buildDbStatus?.status === "running" ? "DB 재구축 중..." : "DB 재구축"}
          </button>
          {buildDbStatus?.status === "done" && <p className="text-xs text-green-600 mt-2">완료!</p>}
          {buildDbStatus?.status === "error" && <p className="text-xs text-red-600 mt-2">오류 발생</p>}
        </div>
      )}

      {activeApp === "app1" && (
        <div className="border-t border-black/10 dark:border-white/15 pt-4">
          <h2 className="text-sm font-semibold mb-2">빠른 파이프라인 실행</h2>
          <p className="text-xs text-zinc-500 mb-1.5">기본 설정으로 즉시 실행 (커스텀은 3~4번 메뉴 이용)</p>
          <button
            onClick={() => extractMutation.mutate()}
            disabled={extractMutation.isPending || extractStatus?.status === "running"}
            className="w-full rounded border border-black/15 dark:border-white/20 text-sm py-1.5 mb-2 disabled:opacity-50"
          >
            {extractMutation.isPending || extractStatus?.status === "running" ? "1. 특징 추출 중..." : "1. 특징 추출"}
          </button>
          {extractStatus?.status === "done" && <p className="text-xs text-green-600 mb-2">완료!</p>}
          {extractStatus?.status === "error" && <p className="text-xs text-red-600 mb-2">오류 발생</p>}

          <button
            onClick={() => trainMutation.mutate()}
            disabled={trainMutation.isPending || trainStatus?.status === "running"}
            className="w-full rounded border border-black/15 dark:border-white/20 text-sm py-1.5 disabled:opacity-50"
          >
            {trainMutation.isPending || trainStatus?.status === "running"
              ? "2. 모델 학습 중..."
              : "2. 모델 학습 (빠른 학습: 전체 특징·COVID 상태·6개 알고리즘)"}
          </button>
          {trainStatus?.status === "done" && <p className="text-xs text-green-600 mt-2">완료!</p>}
          {trainStatus?.status === "error" && <p className="text-xs text-red-600 mt-2">오류 발생</p>}
        </div>
      )}

      <div className="border-t border-black/10 dark:border-white/15 pt-4">
        <h2 className="text-sm font-semibold mb-2">저장된 모델</h2>
        <ul className="text-xs text-zinc-500 dark:text-zinc-400 space-y-1">
          {modelList?.map((m) => (
            <li key={m.file}>
              {m.is_final && "⭐ "}
              {m.name} ({m.size_kb.toFixed(1)}KB)
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}
