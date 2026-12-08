import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  type AppConfig,
  type CapturedShortcutPayload,
  type HudState,
  type LaunchAtLoginStatus,
  type PermissionSection,
  type PermissionStatus,
  type SettingsTabId,
  type SetupState,
  type ShortcutTarget,
  type SystemStatus,
} from "../types/index.ts";
import {
  mockConfig,
  mockHudState,
  mockSetupState,
  mockSystemStatus,
} from "./tauriMocks.ts";

const HUD_EVENT_NAME = "coesh:hud-state";
const SETUP_EVENT_NAME = "coesh:setup-state";
const SETTINGS_TAB_EVENT_NAME = "coesh:settings-tab";
const SHORTCUT_CAPTURED_EVENT_NAME = "coesh:shortcut-captured";

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function logFrontend(message: string): void {
  if (isTauriRuntime()) {
    void invoke("log_frontend", { message });
  }
}

export async function fetchInitialHudState(): Promise<HudState> {
  if (!isTauriRuntime()) return mockHudState();
  return invoke<HudState>("get_hud_state");
}

export async function subscribeHudState(
  handler: (state: HudState) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<HudState>(HUD_EVENT_NAME, (event) => handler(event.payload));
}

export async function fetchSetupState(): Promise<SetupState> {
  if (!isTauriRuntime()) return mockSetupState();
  return invoke<SetupState>("get_setup_state");
}

export async function subscribeSetupState(
  handler: (state: SetupState) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<SetupState>(SETUP_EVENT_NAME, (event) =>
    handler(event.payload),
  );
}

export async function startModelDownload(): Promise<SetupState> {
  if (!isTauriRuntime()) return mockSetupState();
  return invoke<SetupState>("start_model_download");
}

export async function downloadModel(modelId: string): Promise<SetupState> {
  if (!isTauriRuntime()) return mockSetupState();
  return invoke<SetupState>("download_model", { modelId });
}

export async function cancelModelDownload(
  modelId: string,
): Promise<SetupState> {
  if (!isTauriRuntime()) return mockSetupState();
  return invoke<SetupState>("cancel_model_download", { modelId });
}

export async function deleteModel(modelId: string): Promise<SetupState> {
  if (!isTauriRuntime()) return mockSetupState();
  return invoke<SetupState>("delete_model", { modelId });
}

export async function activateModel(modelId: string): Promise<AppConfig> {
  if (!isTauriRuntime()) return mockConfig();
  return invoke<AppConfig>("activate_model", { modelId });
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
  if (!isTauriRuntime()) return mockConfig();
  return invoke<AppConfig>("get_config");
}

export async function fetchDefaultConfig(): Promise<AppConfig> {
  if (!isTauriRuntime()) return mockConfig();
  return invoke<AppConfig>("get_default_config");
}

export async function saveConfig(config: AppConfig): Promise<AppConfig> {
  if (!isTauriRuntime()) return config;
  return invoke<AppConfig>("update_config", { config });
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  if (!isTauriRuntime()) return mockSystemStatus();
  return invoke<SystemStatus>("get_system_status");
}

export async function checkMacosPermissions(): Promise<PermissionStatus> {
  if (!isTauriRuntime()) {
    return { accessibility: true, input_monitoring: true, microphone: true };
  }
  return invoke<PermissionStatus>("check_macos_permissions");
}

export async function openMacosPermissionSettings(
  section: PermissionSection,
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_macos_permission_settings", { section });
}

export async function openConfigFile(): Promise<string> {
  if (!isTauriRuntime()) return "";
  return invoke<string>("open_config_file");
}

export async function openModelsDir(): Promise<string> {
  if (!isTauriRuntime()) return "";
  return invoke<string>("open_models_dir");
}

export async function notifySettingsWindowReady(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("settings_window_ready");
}

export async function subscribeSettingsTab(
  handler: (tab: SettingsTabId) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<string>(SETTINGS_TAB_EVENT_NAME, (event) => {
    const val = event.payload;
    if (
      val === "general" ||
      val === "llm" ||
      val === "models" ||
      val === "permissions"
    ) {
      handler(val);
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
  if (!isTauriRuntime()) return () => {};
  return listen<CapturedShortcutPayload>(
    SHORTCUT_CAPTURED_EVENT_NAME,
    (event) => handler(event.payload),
  );
}

let mockLaunchAtLoginState: LaunchAtLoginStatus = "disabled";

export async function fetchLaunchAtLogin(): Promise<LaunchAtLoginStatus> {
  if (!isTauriRuntime()) return mockLaunchAtLoginState;
  return invoke<LaunchAtLoginStatus>("get_launch_at_login");
}

export async function setLaunchAtLogin(
  enabled: boolean,
): Promise<LaunchAtLoginStatus> {
  if (!isTauriRuntime()) {
    mockLaunchAtLoginState = enabled ? "enabled" : "disabled";
    return mockLaunchAtLoginState;
  }
  return invoke<LaunchAtLoginStatus>("set_launch_at_login", { enabled });
}
