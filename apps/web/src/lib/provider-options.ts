import type { AIProvider } from "@/types/api";

export const generationProviderOptions: { label: string; value: AIProvider }[] = [
  { label: "Mock", value: "mock" },
  { label: "Gemini", value: "gemini" },
  { label: "DeepSeek V4 Flash", value: "deepseek_v4_flash" },
  { label: "DeepSeek V4 Pro", value: "deepseek_v4_pro" },
];

export function providerModelLabel(
  provider: string,
  model: string | null | undefined,
) {
  if (provider === "deepseek" && model === "deepseek-v4-flash") {
    return "DeepSeek V4 Flash";
  }
  if (provider === "deepseek" && model === "deepseek-v4-pro") {
    return "DeepSeek V4 Pro";
  }
  if (provider === "deepseek_v4_flash") {
    return "DeepSeek V4 Flash";
  }
  if (provider === "deepseek_v4_pro") {
    return "DeepSeek V4 Pro";
  }
  if (provider === "gemini") {
    return model ? `Gemini (${model})` : "Gemini";
  }
  if (provider === "mock") {
    return "Mock";
  }
  return model ? `${provider} (${model})` : provider;
}
