import { prebuiltAppConfig, type AppConfig } from "@mlc-ai/web-llm";

/**
 * Backend API URL (FastAPI + LangGraph).
 * Uses relative `/api/...` paths so both Vercel production and Vite dev proxy work seamlessly.
 */
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

/**
 * Final SFT V3 Qwen2.5-3B MLC Model Configuration
 * ----------------------------------------------
 * Reuses WebLLM's prebuilt Qwen2.5-3B q4f16_1 WASM model_lib.
 */
export const MODEL_LABEL = "Chess SFT V3 3B";
export const MODEL_ID = "chess-qwen2.5-3b-sft-v3-q4f16_1-MLC";
export const MODEL_HF_URL =
  "https://huggingface.co/sujalgawas/chess-qwen2.5-3b-sft-v3-q4f16_1-MLC/resolve/main/";

const PREBUILT_WASM_SOURCE_ID = "Qwen2.5-3B-Instruct-q4f16_1-MLC";

/**
 * Builds the WebLLM AppConfig for the SFT V3 Hugging Face model.
 */
export function buildWebLLMAppConfig(): AppConfig {
  const stockEntry = prebuiltAppConfig.model_list.find(
    (m) => m.model_id === PREBUILT_WASM_SOURCE_ID
  );

  return {
    cacheBackend: "indexeddb",
    model_list: [
      {
        model: MODEL_HF_URL,
        model_id: MODEL_ID,
        model_lib: stockEntry?.model_lib ?? "",
        vram_required_MB: stockEntry?.vram_required_MB ?? 2504.76,
        low_resource_required: stockEntry?.low_resource_required ?? true,
        overrides: stockEntry?.overrides ?? { context_window_size: 4096 },
      },
    ],
  };
}
