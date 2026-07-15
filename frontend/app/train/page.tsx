import { AlgorithmTrainingForm } from "@/components/train/AlgorithmTrainingForm";

export default function TrainPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">알고리즘 선택 &amp; 학습</h1>
        <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
          &apos;변수 선택&apos;에서 지정한 X/Y/전처리 설정으로, 아래에서 고른 알고리즘들을 학습합니다.
        </p>
      </div>
      <AlgorithmTrainingForm />
    </div>
  );
}
