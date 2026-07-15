import { create } from "zustand";
import { LLM_PROVIDERS, type LlmProvider } from "@/lib/types";

type LlmSettingsState = {
  provider: LlmProvider;
  apiKey: string;
  connected: boolean;
  setProvider: (p: LlmProvider) => void;
  setApiKey: (k: string) => void;
  setConnected: (c: boolean) => void;
};

export const useLlmSettings = create<LlmSettingsState>((set) => ({
  provider: LLM_PROVIDERS[0],
  apiKey: "",
  connected: false,
  setProvider: (p) => set({ provider: p }),
  setApiKey: (k) => set({ apiKey: k }),
  setConnected: (c) => set({ connected: c }),
}));
