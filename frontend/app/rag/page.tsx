"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLlmSettings } from "@/store/llmSettings";
import { RagCorpusPanel } from "@/components/rag/RagCorpusPanel";
import { RetrievedDocsList } from "@/components/rag/RetrievedDocsList";

const EXAMPLE_QUESTIONS = [
  "특징 추출은 어떻게 이루어지나요?",
  "어떤 모델의 성능이 가장 좋은가요?",
  "vowel-a 음성은 왜 녹음하나요?",
  "모델 학습은 어떤 방식으로 진행되나요?",
  "당뇨가 있는 참여자에 대해 알려줘",
];

export default function RagPage() {
  const { provider, apiKey, connected } = useLlmSettings();
  const [selectedExample, setSelectedExample] = useState("직접 입력");
  const [question, setQuestion] = useState("");

  const effectiveQuestion = selectedExample === "직접 입력" ? question : selectedExample;

  const mutation = useMutation({
    mutationFn: () => api.ragQuery(provider, apiKey, effectiveQuestion),
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">RAG 질의</h1>
        <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
          Text-to-SQL이 구조화된 DB를 SQL로 조회하는 방식이라면, 이 탭은 참여자 데이터와 프로젝트 문서를 텍스트로 색인해
          질문과 유사한 문서를 검색(TF-IDF)한 뒤, 그 문서만 근거로 LLM이 답변을 생성하는 검색 증강 생성(RAG) 방식입니다.
        </p>
      </div>

      <RagCorpusPanel />

      <select
        className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
        value={selectedExample}
        onChange={(e) => {
          setSelectedExample(e.target.value);
          if (e.target.value !== "직접 입력") setQuestion(e.target.value);
        }}
      >
        <option>직접 입력</option>
        {EXAMPLE_QUESTIONS.map((q) => (
          <option key={q} value={q}>
            {q}
          </option>
        ))}
      </select>
      <input
        type="text"
        placeholder="질문을 입력하세요"
        value={effectiveQuestion}
        onChange={(e) => {
          setSelectedExample("직접 입력");
          setQuestion(e.target.value);
        }}
        className="w-full rounded border border-black/15 dark:border-white/20 bg-transparent px-2 py-1 text-sm"
      />
      <button
        onClick={() => mutation.mutate()}
        disabled={!connected || !effectiveQuestion || mutation.isPending}
        className="rounded bg-blue-600 text-white text-sm px-4 py-2 disabled:opacity-50"
      >
        {mutation.isPending ? "검색 및 답변 생성 중..." : "질의"}
      </button>
      {!connected && (
        <p className="text-amber-600 text-sm">먼저 사이드바에서 API Key를 입력하고 연결 확인을 해주세요.</p>
      )}

      {mutation.data && (
        <div className="space-y-4 pt-2">
          {mutation.data.error && <p className="text-red-600 text-sm">{mutation.data.error}</p>}
          {mutation.data.answer && (
            <div className="rounded bg-blue-50 dark:bg-blue-950/40 p-3 text-sm whitespace-pre-wrap">
              {mutation.data.answer}
            </div>
          )}
          <RetrievedDocsList docs={mutation.data.retrieved} />
        </div>
      )}
    </div>
  );
}
