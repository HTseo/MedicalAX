import { VariableSelectionForm } from "@/components/variables/VariableSelectionForm";

export default function VariablesPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">변수 선택 (X/Y)</h1>
        <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
          학습에 사용할 목표 변수(Y)와 입력 특징(X), 전처리 방식을 선택하세요. 여기서의 선택은 다음 단계인
          &apos;알고리즘 선택 &amp; 학습&apos;에 그대로 반영됩니다.
        </p>
      </div>
      <VariableSelectionForm />
    </div>
  );
}
