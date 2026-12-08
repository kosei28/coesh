export type HudPhase =
  | "idle"
  | "listening"
  | "polishing"
  | "editing"
  | "reviewing"
  | "done"
  | "error";

export type SessionMode = "dictate" | "edit";

export interface HudState {
  visible: boolean;
  phase: HudPhase;
  mode: SessionMode;
  shortcutLabel: string;
  asrModelLabel: string;
  llmModelLabel: string;
  audioLevel: number;
  committedText: string;
  provisionalText: string;
  selectedText: string | null;
  llmOutput: string;
  isThinking: boolean;
  errorMessage: string | null;
  asrReady: boolean;
  llmReady: boolean;
  permissionsOk: boolean;
}

export const INITIAL_HUD_STATE: HudState = {
  visible: false,
  phase: "idle",
  mode: "dictate",
  shortcutLabel: "Right ⌥ Option",
  asrModelLabel: "Transcribe 2 Nano",
  llmModelLabel: "Gemma 4 E4B",
  audioLevel: 0,
  committedText: "",
  provisionalText: "",
  selectedText: null,
  llmOutput: "",
  isThinking: false,
  errorMessage: null,
  asrReady: false,
  llmReady: false,
  permissionsOk: true,
};

export type SetupPhase =
  | "confirm"
  | "downloading"
  | "loading"
  | "ready"
  | "error";

export type ModelItemStatus =
  | "missing"
  | "downloading"
  | "verifying"
  | "ready"
  | "error";

export interface ModelDownloadItem {
  id: string;
  name: string;
  role: string;
  repo: string;
  status: ModelItemStatus;
  downloadedBytes: number;
  totalBytes: number;
  speedBps: number;
}

export interface SetupState {
  needsDownload: boolean;
  phase: SetupPhase;
  models: ModelDownloadItem[];
  errorMessage: string | null;
  modelsDir: string;
}

export const INITIAL_SETUP_STATE: SetupState = {
  needsDownload: true,
  phase: "confirm",
  models: [],
  errorMessage: null,
  modelsDir: "",
};
