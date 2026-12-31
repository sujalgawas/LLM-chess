import {
  CreateMLCEngine,
  deleteChatConfigInCache,
  deleteModelAllInfoInCache,
  type InitProgressReport,
  type MLCEngineInterface,
} from "@mlc-ai/web-llm";
import { buildWebLLMAppConfig, MODEL_ID } from "../config/modelConfig";

export interface WebGPUStatus {
  supported: boolean;
  adapterName?: string;
  reason?: string;
}

interface AdapterOptions {
  powerPreference?: "low-power" | "high-performance";
  forceFallbackAdapter?: boolean;
}

interface GPUAdapterLike {
  info?: {
    vendor?: string;
    architecture?: string;
    device?: string;
    description?: string;
  };
}

interface GPULike {
  requestAdapter: (options?: AdapterOptions) => Promise<GPUAdapterLike | null>;
}

type GpuNavigator = Navigator & { gpu?: GPULike };

let fallbackInstalled = false;

/**
 * WebLLM's detectGPUDevice() hardcodes `{ powerPreference: "high-performance" }`.
 * On some Windows/hybrid-GPU setups, that returns null even when `requestAdapter()`
 * or `{ powerPreference: "low-power" }` succeeds. This wraps `requestAdapter` once
 * so WebLLM transparently falls back instead of throwing "Unable to find a compatible GPU".
 */
function installWebGPUAdapterFallback(): void {
  if (fallbackInstalled || typeof navigator === "undefined") return;
  const gpu = (navigator as GpuNavigator).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") return;

  const proto = Object.getPrototypeOf(gpu) as GPULike | null;
  const target =
    proto && typeof proto.requestAdapter === "function" ? proto : gpu;
  const original = target.requestAdapter;

  try {
    target.requestAdapter = async function (
      this: GPULike,
      options?: AdapterOptions
    ) {
      const primary = await original.call(this, options);
      if (primary) return primary;

      if (options?.powerPreference) {
        const defaultAdapter = await original.call(this);
        if (defaultAdapter) return defaultAdapter;

        const altPref =
          options.powerPreference === "high-performance"
            ? "low-power"
            : "high-performance";
        const altAdapter = await original.call(this, {
          powerPreference: altPref,
        });
        if (altAdapter) return altAdapter;
      }

      return null;
    };
    fallbackInstalled = true;
  } catch {
    // Ignore if browser marks GPU.prototype.requestAdapter non-writable
  }
}

/**
 * Checks whether WebGPU is available in the current browser environment.
 */
export async function checkWebGPUSupport(): Promise<WebGPUStatus> {
  if (typeof window !== "undefined" && !window.isSecureContext) {
    return {
      supported: false,
      reason:
        "WebGPU requires a secure context. Open this app on http://localhost:5173 (or HTTPS), not a LAN IP.",
    };
  }

  if (typeof navigator === "undefined") {
    return {
      supported: false,
      reason: "Navigator is unavailable.",
    };
  }

  const gpu = (navigator as GpuNavigator).gpu;
  if (!gpu) {
    return {
      supported: false,
      reason:
        "navigator.gpu is not exposed in this browser. Open in Chrome/Edge 113+ with Hardware Acceleration enabled.",
    };
  }

  installWebGPUAdapterFallback();

  try {
    const adapter =
      (await gpu.requestAdapter({ powerPreference: "high-performance" })) ??
      (await gpu.requestAdapter()) ??
      (await gpu.requestAdapter({ powerPreference: "low-power" }));

    if (!adapter) {
      const softwareAdapter = await gpu
        .requestAdapter({ forceFallbackAdapter: true })
        .catch(() => null);

      return {
        supported: false,
        reason: softwareAdapter
          ? "Hardware GPU adapter unavailable (only software WebGPU found). Restart Chrome/Edge or check chrome://gpu and Graphics Settings."
          : "navigator.gpu.requestAdapter() returned null for all GPU modes. Check Hardware Acceleration in browser settings, restart the browser, or verify at https://webgpureport.org/.",
      };
    }

    const name =
      adapter.info?.description ||
      adapter.info?.device ||
      adapter.info?.vendor ||
      "WebGPU Adapter";

    return { supported: true, adapterName: name };
  } catch (err) {
    return {
      supported: false,
      reason:
        err instanceof Error ? err.message : "Failed to query WebGPU adapter.",
    };
  }
}

let engineInstance: MLCEngineInterface | null = null;
let loadedModelId: string | null = null;

export function getLoadedModelId(): string | null {
  return loadedModelId;
}

export function getEngine(): MLCEngineInterface | null {
  return engineInstance;
}

export async function clearModelCache(): Promise<void> {
  if (engineInstance && loadedModelId === MODEL_ID) {
    await engineInstance.unload().catch(() => undefined);
    engineInstance = null;
    loadedModelId = null;
  }

  const appConfig = buildWebLLMAppConfig();
  await deleteModelAllInfoInCache(MODEL_ID, appConfig).catch(() => undefined);
  await deleteModelAllInfoInCache(MODEL_ID, {
    ...appConfig,
    cacheBackend: "cache",
  }).catch(() => undefined);
}

/**
 * Initializes (or reloads) the SFT V3 WebLLM engine with progress reporting.
 */
export async function initWebLLMEngine(
  onProgress: (report: InitProgressReport) => void
): Promise<MLCEngineInterface> {
  installWebGPUAdapterFallback();

  if (engineInstance && loadedModelId === MODEL_ID) {
    return engineInstance;
  }

  if (engineInstance) {
    await engineInstance.unload();
    engineInstance = null;
    loadedModelId = null;
  }

  const appConfig = buildWebLLMAppConfig();
  // Always refresh mlc-chat-config.json (2 KB) so updated HF configs aren't shadowed by stale Cache API entries
  await deleteChatConfigInCache(MODEL_ID, appConfig).catch(() => undefined);

  const engine = await CreateMLCEngine(MODEL_ID, {
    appConfig,
    initProgressCallback: onProgress,
  });

  engineInstance = engine;
  loadedModelId = MODEL_ID;
  return engine;
}
