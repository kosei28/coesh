import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  INITIAL_HUD_STATE,
  INITIAL_SETUP_STATE,
  type HudState,
  type SetupState,
} from "../types/hud.ts";

export const HUD_EVENT_NAME = "koe:hud-state";
export const SETUP_EVENT_NAME = "koe:setup-state";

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
      ...INITIAL_SETUP_STATE,
      models: [
        {
          id: "asr",
          name: "Cohere Transcribe 2 Nano (公式)",
          role: "音声認識 (ASR / Metal)",
          repo: "CohereLabs/cohere-transcribe-2.0-nano",
          status: "missing",
          downloadedBytes: 0,
          totalBytes: 913_966_034,
          speedBps: 0,
        },
        {
          id: "llm",
          name: "Gemma 4 E4B QAT (Google 公式)",
          role: "選択テキストの AI 編集 (LLM / Metal)",
          repo: "google/gemma-4-E4B-it-qat-q4_0-gguf / gemma-4-E4B_q4_0-it.gguf",
          status: "missing",
          downloadedBytes: 0,
          totalBytes: 5_154_941_280,
          speedBps: 0,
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
