import { FinalModelBuilder } from "@/components/final-model/FinalModelBuilder";

export default function FinalModelPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">최종모델 선택</h1>
        <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
          학습된 모델 중 하나를 최종모델로 지정하거나, 여러 모델을 Voting/Stacking으로 결합한 앙상블을 만들어
          최종모델로 지정할 수 있습니다. 최종모델은 &apos;추론&apos; 페이지의 기본 선택 모델로 사용됩니다.
        </p>
      </div>
      <FinalModelBuilder />
    </div>
  );
}
