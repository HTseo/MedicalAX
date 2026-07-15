import { create } from "zustand";
import { AUDIO_TYPES, DEMOGRAPHIC_COLUMNS, type Algorithm, type ScalerType, type TargetColumn } from "@/lib/types";

const DEFAULT_FEATURE_GROUPS = AUDIO_TYPES.map((t) => t.replace(/-/g, "_"));

type MlConfigState = {
  target: TargetColumn;
  featureGroups: string[];
  demographicColumns: string[];
  scaler: ScalerType;
  testSplit: number;
  algorithms: Algorithm[];
  setTarget: (t: TargetColumn) => void;
  setFeatureGroups: (g: string[]) => void;
  setDemographicColumns: (g: string[]) => void;
  setScaler: (s: ScalerType) => void;
  setTestSplit: (n: number) => void;
  setAlgorithms: (a: Algorithm[]) => void;
};

// 기본값은 기존 고정 파이프라인(train.py)과 동일하게 맞춰, /variables를 한 번도
// 열지 않은 사용자도 사이드바의 "빠른 학습" 버튼과 동일한 결과를 얻도록 한다.
export const useMlConfig = create<MlConfigState>((set) => ({
  target: "covid_status",
  featureGroups: DEFAULT_FEATURE_GROUPS,
  demographicColumns: [...DEMOGRAPHIC_COLUMNS],
  scaler: "standard",
  testSplit: 0.2,
  algorithms: ["random_forest", "xgboost", "lightgbm", "svm", "logistic_regression", "mlp"],
  setTarget: (target) =>
    set((state) => ({
      target,
      demographicColumns: state.demographicColumns.filter((c) => c !== target),
    })),
  setFeatureGroups: (featureGroups) => set({ featureGroups }),
  setDemographicColumns: (demographicColumns) => set({ demographicColumns }),
  setScaler: (scaler) => set({ scaler }),
  setTestSplit: (testSplit) => set({ testSplit }),
  setAlgorithms: (algorithms) => set({ algorithms }),
}));
