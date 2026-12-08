export type ModifierKey =
  | "left_option"
  | "right_option"
  | "left_command"
  | "right_command"
  | "left_control"
  | "right_control"
  | "left_shift"
  | "right_shift"
  | "fn";

export type ShortcutConfig =
  | { kind: "modifier_only"; modifier: ModifierKey }
  | { kind: "key_combo"; keycode: number; modifiers: ModifierKey[] };

export type ShortcutTarget = "push_to_talk" | "confirm" | "cancel";

export interface CapturedShortcutPayload {
  target: ShortcutTarget;
  shortcut: ShortcutConfig;
}

export interface AsrConfig {
  provider: string;
  model: string;
  language: string | null;
  output_mode: string;
  local_model_dir: string | null;
  hf_repo: string | null;
  endpoint: string;
  api_key: string | null;
}

export interface LlmConfig {
  provider: string;
  model: string;
  local_model_path: string | null;
  gguf_url: string | null;
  endpoint: string;
  api_key: string | null;
  temperature: number;
  edit_reasoning: boolean;
  polish_reasoning: boolean;
  reasoning_budget_tokens: number;
  polish_dictation: boolean;
  use_surrounding_context: boolean;
  edit_system_prompt: string;
  polish_system_prompt: string;
}

export interface VadConfig {
  speech_rms_threshold: number;
  min_speech_ms: number;
  max_chunk_ms: number;
  provisional_interval_ms: number;
}

export interface InputConfig {
  clipboard_fallback_for_selection: boolean;
  restore_clipboard: boolean;
  paste_delay_ms: number;
}

export interface AppConfig {
  open_settings_on_startup: boolean;
  shortcut: ShortcutConfig;
  confirm_shortcut: ShortcutConfig;
  cancel_shortcut: ShortcutConfig;
  asr: AsrConfig;
  llm: LlmConfig;
  vad: VadConfig;
  input: InputConfig;
}

export type PermissionSection =
  | "accessibility"
  | "input_monitoring"
  | "microphone";

export interface PermissionStatus {
  accessibility: boolean;
  input_monitoring: boolean;
  microphone: boolean;
}

export interface ProviderHealth {
  ready: boolean;
  provider: string;
  model: string;
  detail: string;
}

export interface SystemStatus {
  permissions: PermissionStatus;
  asr: ProviderHealth;
  llm: ProviderHealth;
  configPath: string;
}

export type SettingsTabId = "general" | "ai" | "models" | "permissions";
