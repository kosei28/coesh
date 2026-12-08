import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  INITIAL_HUD_STATE,
  INITIAL_SETUP_STATE,
  type AppConfig,
  type CapturedShortcutPayload,
  type HudState,
  type PermissionStatus,
  type SettingsTabId,
  type SetupState,
  type ShortcutTarget,
  type SystemStatus,
} from "../types/hud.ts";

export const HUD_EVENT_NAME = "koe:hud-state";
export const SETUP_EVENT_NAME = "koe:setup-state";
export const SETTINGS_TAB_EVENT_NAME = "koe:settings-tab";
export const SHORTCUT_CAPTURED_EVENT_NAME = "koe:shortcut-captured";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function fetchInitialHudState(): Promise<HudState> {
  if (!isTauriRuntime()) {
    return {
      ...INITIAL_HUD_STATE,
      visible: true,
      phase: "listening",
      mode: "dictate",
      audioLevel: 0.42,
      committedText: "右Optionを押している間、リアルタイムに音声認識します。",
      provisionalText: "ローカル組み込みランタイムで動作します。",
      asrReady: true,
      llmReady: true,
      permissionsOk: true,
    };
  }
  return invoke<HudState>("get_hud_state");
}

export async function subscribeHudState(
  handler: (state: HudState) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<HudState>(HUD_EVENT_NAME, (event) => {
    handler(event.payload);
  });
}

export async function fetchSetupState(): Promise<SetupState> {
  if (!isTauriRuntime()) {
    return {
      needsDownload: false,
      hasActiveDownloads: false,
      totalDiskBytes: 6_068_907_314,
      models: [
        {
          id: "cohere-transcribe-2.0-nano",
          kind: "asr",
          modelKey: "CohereLabs/cohere-transcribe-2.0-nano",
          name: "Cohere Transcribe 2 Nano",
          specLabel: "450M · 高速",
          description: "省メモリで高速に認識（推奨）",
          repo: "CohereLabs/cohere-transcribe-2.0-nano",
          status: "ready",
          downloadedBytes: 913_966_034,
          totalBytes: 913_966_034,
          speedBps: 0,
          errorMessage: null,
          isActive: true,
          isLoading: false,
          isLoaded: true,
          canDelete: false,
        },
        {
          id: "cohere-transcribe-2.0",
          kind: "asr",
          modelKey: "CohereLabs/cohere-transcribe-2.0",
          name: "Cohere Transcribe 2",
          specLabel: "2B · 高精度",
          description: "長文や専門用語に強い高精度モデル（BF16）",
          repo: "CohereLabs/cohere-transcribe-2.0",
          status: "not_downloaded",
          downloadedBytes: 0,
          totalBytes: 4_296_642_188,
          speedBps: 0,
          errorMessage: null,
          isActive: false,
          isLoading: false,
          isLoaded: false,
          canDelete: false,
        },
        {
          id: "gemma-4-e4b",
          kind: "llm",
          modelKey: "gemma-4-E4B-it",
          name: "Gemma 4 E4B QAT",
          specLabel: "4B · Q4_0",
          description: "文章整形・AI 編集用のローカルモデル",
          repo: "google/gemma-4-E4B-it-qat-q4_0-gguf",
          status: "ready",
          downloadedBytes: 5_154_941_280,
          totalBytes: 5_154_941_280,
          speedBps: 0,
          errorMessage: null,
          isActive: true,
          isLoading: false,
          isLoaded: true,
          canDelete: false,
        },
      ],
      modelsDir: "~/Library/Application Support/com.koe.app/models",
    };
  }
  return invoke<SetupState>("get_setup_state");
}

export async function subscribeSetupState(
  handler: (state: SetupState) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<SetupState>(SETUP_EVENT_NAME, (event) => {
    handler(event.payload);
  });
}

export async function startModelDownload(): Promise<SetupState> {
  if (!isTauriRuntime()) {
    return INITIAL_SETUP_STATE;
  }
  return invoke<SetupState>("start_model_download");
}

export async function downloadModel(modelId: string): Promise<SetupState> {
  if (!isTauriRuntime()) {
    return INITIAL_SETUP_STATE;
  }
  return invoke<SetupState>("download_model", { modelId });
}

export async function cancelModelDownload(
  modelId: string,
): Promise<SetupState> {
  if (!isTauriRuntime()) {
    return INITIAL_SETUP_STATE;
  }
  return invoke<SetupState>("cancel_model_download", { modelId });
}

export async function deleteModel(modelId: string): Promise<SetupState> {
  if (!isTauriRuntime()) {
    return INITIAL_SETUP_STATE;
  }
  return invoke<SetupState>("delete_model", { modelId });
}

export async function activateModel(modelId: string): Promise<AppConfig> {
  if (!isTauriRuntime()) {
    return fetchConfig();
  }
  return invoke<AppConfig>("activate_model", { modelId });
}

export async function dismissSetup(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("dismiss_setup");
}

export async function confirmEdit(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("confirm_edit");
}

export async function cancelEdit(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_edit");
}

export async function updateOverlayCardRect(
  left: number,
  top: number,
  width: number,
  height: number,
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("update_overlay_card_rect", { left, top, width, height });
}

export async function fetchConfig(): Promise<AppConfig> {
  if (!isTauriRuntime()) {
    return {
      open_settings_on_startup: true,
      shortcut: { kind: "modifier_only", modifier: "right_option" },
      confirm_shortcut: { kind: "key_combo", keycode: 36, modifiers: [] },
      cancel_shortcut: { kind: "key_combo", keycode: 53, modifiers: [] },
      asr: {
        provider: "embedded_cohere_nano",
        model: "CohereLabs/cohere-transcribe-2.0-nano",
        language: "ja",
        output_mode: "clean",
        local_model_dir: null,
        hf_repo: null,
        endpoint: "http://127.0.0.1:18421",
        api_key: null,
      },
      llm: {
        provider: "embedded_llama_cpp",
        model: "gemma-4-E4B-it",
        local_model_path: null,
        gguf_url: null,
        endpoint: "http://127.0.0.1:11434",
        api_key: null,
        temperature: 0.2,
        edit_reasoning: true,
        polish_reasoning: false,
        reasoning_budget_tokens: 256,
        polish_dictation: true,
        use_surrounding_context: true,
        edit_system_prompt: "",
        polish_system_prompt: "",
      },
      vad: {
        speech_rms_threshold: 0.003,
        min_speech_ms: 200,
        max_chunk_ms: 35000,
        split_search_window_ms: 5000,
        provisional_interval_ms: 400,
      },
      input: {
        clipboard_fallback_for_selection: true,
        restore_clipboard: true,
        paste_delay_ms: 110,
      },
    };
  }
  return invoke<AppConfig>("get_config");
}

export async function fetchDefaultConfig(): Promise<AppConfig> {
  if (!isTauriRuntime()) {
    return fetchConfig();
  }
  return invoke<AppConfig>("get_default_config");
}

export async function saveConfig(config: AppConfig): Promise<AppConfig> {
  if (!isTauriRuntime()) return config;
  return invoke<AppConfig>("update_config", { config });
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  if (!isTauriRuntime()) {
    return {
      permissions: {
        accessibility: true,
        input_monitoring: true,
        microphone: true,
      },
      asr: {
        ready: true,
        provider: "embedded_cohere_nano",
        model: "CohereLabs/cohere-transcribe-2.0-nano",
        detail: "Loaded (Metal)",
      },
      llm: {
        ready: true,
        provider: "embedded_llama_cpp",
        model: "gemma-4-E4B-it",
        detail: "Loaded (Metal)",
      },
      configPath: "~/Library/Application Support/com.koe.app/config.json",
    };
  }
  return invoke<SystemStatus>("get_system_status");
}

export async function checkMacosPermissions(): Promise<PermissionStatus> {
  if (!isTauriRuntime()) {
    return { accessibility: true, input_monitoring: true, microphone: true };
  }
  return invoke<PermissionStatus>("check_macos_permissions");
}

export async function requestMacosPermissions(): Promise<PermissionStatus> {
  if (!isTauriRuntime()) {
    return { accessibility: true, input_monitoring: true, microphone: true };
  }
  return invoke<PermissionStatus>("request_macos_permissions");
}

export async function openMacosPermissionSettings(
  section: "accessibility" | "input_monitoring" | "microphone",
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_macos_permission_settings", { section });
}

export async function openConfigFile(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_config_file");
}

export async function openModelsDir(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_models_dir");
}

export async function notifySettingsWindowReady(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("settings_window_ready");
}

export async function subscribeSettingsTab(
  handler: (tab: SettingsTabId) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<string>(SETTINGS_TAB_EVENT_NAME, (event) => {
    const val = event.payload;
    if (
      val === "general" ||
      val === "ai" ||
      val === "models" ||
      val === "permissions"
    ) {
      handler(val);
    } else if (val === "voice") {
      handler("ai");
    }
  });
}

export async function startShortcutCapture(
  target: ShortcutTarget,
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("start_shortcut_capture", { target });
}

export async function cancelShortcutCapture(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_shortcut_capture");
}

export async function subscribeShortcutCaptured(
  handler: (payload: CapturedShortcutPayload) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<CapturedShortcutPayload>(
    SHORTCUT_CAPTURED_EVENT_NAME,
    (event) => {
      handler(event.payload);
    },
  );
}
