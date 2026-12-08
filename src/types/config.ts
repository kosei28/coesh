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

export type ExternalModelKind = "asr" | "llm";

export interface ExternalModelConfig {
  id: string;
  kind: ExternalModelKind;
  name: string;
  endpoint: string;
  model: string;
  api_key: string | null;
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
  external_model_id: string | null;
}

export interface LlmModelBinding {
  provider: string;
  model: string;
  endpoint: string;
  api_key: string | null;
  external_model_id: string | null;
}

export interface LlmConfig {
  provider: string;
  model: string;
  local_model_path: string | null;
  gguf_url: string | null;
  endpoint: string;
  api_key: string | null;
  external_model_id: string | null;
  polish_model: LlmModelBinding | null;
  polish_dictation: boolean;
  polish_use_surrounding_context: boolean;
  polish_reasoning: boolean;
  polish_reasoning_budget_tokens: number;
  polish_temperature: number;
  polish_system_prompt: string;
  edit_model: LlmModelBinding | null;
  edit_enabled: boolean;
  edit_use_surrounding_context: boolean;
  edit_reasoning: boolean;
  edit_reasoning_budget_tokens: number;
  edit_temperature: number;
  edit_system_prompt: string;
}

export interface VadConfig {
  speech_rms_threshold: number;
  min_speech_ms: number;
  max_chunk_ms: number;
  provisional_interval_ms: number;
}

export interface InputConfig {
  use_clipboard_fallback: boolean;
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
  external_models: ExternalModelConfig[];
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

export type LaunchAtLoginStatus = "disabled" | "enabled" | "requires_approval";

export type SettingsTabId = "general" | "llm" | "models" | "permissions";
