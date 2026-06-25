import { create } from "zustand";

import type { AIProvider } from "@/types/api";

type AppState = {
  selectedResumeId: string;
  selectedJobDescription: string;
  defaultProvider: AIProvider;
  modelName: string;
  setSelectedResumeId: (value: string) => void;
  setSelectedJobDescription: (value: string) => void;
  setDefaultProvider: (value: AIProvider) => void;
  setModelName: (value: string) => void;
};

export const useAppStore = create<AppState>((set) => ({
  selectedResumeId: "",
  selectedJobDescription: "",
  defaultProvider: "gemini",
  modelName: "gemini-2.5-flash",
  setSelectedResumeId: (value) => set({ selectedResumeId: value }),
  setSelectedJobDescription: (value) => set({ selectedJobDescription: value }),
  setDefaultProvider: (value) => set({ defaultProvider: value }),
  setModelName: (value) => set({ modelName: value }),
}));
