import {
  INITIAL_HUD_STATE,
  type AppConfig,
  type HudState,
  type SetupState,
  type SystemStatus,
} from "../types/index.ts";

export function mockHudState(): HudState {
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

export function mockSetupState(): SetupState {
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
        description: "長文や専門用語に強い高精度モデル（INT8 / Q4）",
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
        description: "文章整形・テキスト編集用のローカルモデル",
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
    modelsDir: "~/Library/Application Support/coesh/models",
  };
}

export function mockConfig(): AppConfig {
  return {
    open_settings_on_startup: true,
    shortcut: { kind: "modifier_only", modifier: "right_option" },
    confirm_shortcut: { kind: "key_combo", keycode: 36, modifiers: [] },
    cancel_shortcut: { kind: "key_combo", keycode: 53, modifiers: [] },
    asr: {
      provider: "embedded_cohere_nano",
      model: "CohereLabs/cohere-transcribe-2.0-nano",
      language: null,
      output_mode: "clean",
      local_model_dir: null,
      hf_repo: null,
      endpoint: "",
      api_key: null,
      external_model_id: null,
    },
    llm: {
      provider: "embedded_llama_cpp",
      model: "gemma-4-E4B-it",
      local_model_path: null,
      gguf_url: null,
      endpoint: "",
      api_key: null,
      external_model_id: null,
      polish_model: null,
      polish_dictation: true,
      polish_use_surrounding_context: true,
      polish_reasoning: false,
      polish_reasoning_budget_tokens: 256,
      polish_temperature: 0.0,
      polish_system_prompt: "",
      edit_model: null,
      edit_enabled: true,
      edit_use_surrounding_context: true,
      edit_reasoning: true,
      edit_reasoning_budget_tokens: 256,
      edit_temperature: 0.2,
      edit_system_prompt: "",
    },
    external_models: [],
    vad: {
      speech_rms_threshold: 0.003,
      min_speech_ms: 200,
      max_chunk_ms: 35000,
      provisional_interval_ms: 400,
    },
    input: {
      use_clipboard_fallback: true,
      restore_clipboard: true,
      paste_delay_ms: 110,
    },
  };
}

export function mockSystemStatus(): SystemStatus {
  return {
    permissions: {
      accessibility: true,
      input_monitoring: true,
      microphone: true,
    },
    asr: {
      ready: true,
      provider: "Cohere Transcribe 2 Nano (Metal 4)",
      model: "CohereLabs/cohere-transcribe-2.0-nano",
      detail: "Loaded on Apple Metal 4 GPU (INT8/Q4)",
    },
    llm: {
      ready: true,
      provider: "Gemma 4 E4B (Metal 4)",
      model: "gemma-4-E4B-it",
      detail: "Loaded in Metal 4 GPU memory",
    },
    configPath: "~/Library/Application Support/coesh/config.json",
  };
}
