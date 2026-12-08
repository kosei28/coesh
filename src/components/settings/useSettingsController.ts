import {
  createMemo,
  createProjection,
  createSignal,
  createStore,
  onSettled,
  reconcile,
} from "solid-js";
import { token } from "../../../styled-system/tokens";
import {
  DEFAULT_CANCEL_SHORTCUT,
  DEFAULT_CONFIRM_SHORTCUT,
  DEFAULT_PTT_SHORTCUT,
} from "../../lib/shortcuts.ts";
import {
  activateModel,
  cancelModelDownload,
  cancelShortcutCapture,
  checkMacosPermissions,
  deleteModel,
  downloadModel,
  fetchConfig,
  fetchDefaultConfig,
  fetchLaunchAtLogin,
  fetchSetupState,
  fetchSystemStatus,
  notifySettingsWindowReady,
  openConfigFile,
  openMacosPermissionSettings,
  openModelsDir,
  saveConfig,
  setLaunchAtLogin,
  startModelDownload,
  startShortcutCapture,
  subscribeSettingsTab,
  subscribeSetupState,
  subscribeShortcutCaptured,
} from "../../lib/tauri.ts";
import {
  INITIAL_SETUP_STATE,
  type AppConfig,
  type AsrConfig,
  type ExternalModelConfig,
  type ExternalModelKind,
  type LaunchAtLoginStatus,
  type LlmConfig,
  type LlmModelBinding,
  type ModelCatalogItem,
  type PermissionSection,
  type PermissionStatus,
  type SettingsTabId,
  type SetupState,
  type ShortcutConfig,
  type ShortcutTarget,
} from "../../types/index.ts";

export interface ExternalModelInput {
  id?: string;
  kind: ExternalModelKind;
  name: string;
  endpoint: string;
  model: string;
  apiKey: string;
}

export type LlmTaskMode = "polish" | "edit";

function createExternalModelId(): string {
  return `ext-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function hasMissingPermissions(perms: PermissionStatus): boolean {
  return !perms.accessibility || !perms.input_monitoring || !perms.microphone;
}

function applyShortcutToConfig(
  prev: AppConfig,
  target: ShortcutTarget,
  shortcut: ShortcutConfig,
): AppConfig {
  if (target === "push_to_talk") return { ...prev, shortcut };
  if (target === "confirm") return { ...prev, confirm_shortcut: shortcut };
  return { ...prev, cancel_shortcut: shortcut };
}

function defaultShortcutFor(target: ShortcutTarget): ShortcutConfig {
  if (target === "push_to_talk") return DEFAULT_PTT_SHORTCUT;
  if (target === "confirm") return DEFAULT_CONFIRM_SHORTCUT;
  return DEFAULT_CANCEL_SHORTCUT;
}

function resolvedLlmBinding(
  llm: LlmConfig,
  mode: LlmTaskMode,
): LlmModelBinding {
  const override = mode === "polish" ? llm.polish_model : llm.edit_model;
  if (override) return override;
  return {
    provider: llm.provider,
    model: llm.model,
    endpoint: llm.endpoint,
    api_key: llm.api_key,
    external_model_id: llm.external_model_id,
  };
}

function matchesExternalAsr(
  asr: AsrConfig,
  ext: ExternalModelConfig,
): boolean {
  if (ext.kind !== "asr" || asr.provider !== "openai_compatible") return false;
  if (asr.external_model_id) return asr.external_model_id === ext.id;
  return (
    asr.endpoint.trim() === ext.endpoint.trim() &&
    asr.model.trim() === ext.model.trim()
  );
}

function matchesExternalLlmBinding(
  binding: LlmModelBinding,
  ext: ExternalModelConfig,
): boolean {
  if (ext.kind !== "llm" || binding.provider !== "openai_compatible") {
    return false;
  }
  if (binding.external_model_id) return binding.external_model_id === ext.id;
  return (
    binding.endpoint.trim() === ext.endpoint.trim() &&
    binding.model.trim() === ext.model.trim()
  );
}

function syncBindingWithExternal(
  binding: LlmModelBinding | null,
  ext: ExternalModelConfig,
): LlmModelBinding | null {
  if (!binding || !matchesExternalLlmBinding(binding, ext)) return binding;
  return {
    ...binding,
    external_model_id: ext.id,
    endpoint: ext.endpoint,
    model: ext.model,
    api_key: ext.api_key,
  };
}

export function useSettingsController() {
  const [activeTab, setActiveTab] = createSignal<SettingsTabId>("general");
  const [config, setConfig] = createSignal<AppConfig | null>(null);
  const [setup, setSetup] = createStore<SetupState>(
    structuredClone(INITIAL_SETUP_STATE),
  );
  const applySetupState = (next: SetupState) =>
    setSetup(reconcile(next, "id"));

  const [permissions, setPermissions] = createSignal<PermissionStatus>({
    accessibility: true,
    input_monitoring: true,
    microphone: true,
  });
  const [launchAtLogin, setLaunchAtLoginState] =
    createSignal<LaunchAtLoginStatus>("disabled");
  const [launchAtLoginBusy, setLaunchAtLoginBusy] = createSignal(false);
  const [saveFeedback, setSaveFeedback] = createSignal<string | null>(null);
  const [errorBanner, setErrorBanner] = createSignal<string | null>(null);
  const [editPromptDraft, setEditPromptDraft] = createSignal("");
  const [polishPromptDraft, setPolishPromptDraft] = createSignal("");
  const [capturingTarget, setCapturingTarget] =
    createSignal<ShortcutTarget | null>(null);
  const [busyModelId, setBusyModelId] = createSignal<string | null>(null);

  let feedbackTimer: number | undefined;
  let userPickedTab = false;

  const flashSaved = (label = "保存しました") => {
    setErrorBanner(null);
    setSaveFeedback(label);
    if (feedbackTimer !== undefined) {
      window.clearTimeout(feedbackTimer);
    }
    feedbackTimer = window.setTimeout(() => {
      setSaveFeedback(null);
    }, 2000);
  };

  const syncPromptDraftsFromConfig = (cfg: AppConfig) => {
    setEditPromptDraft(cfg.llm.edit_system_prompt);
    setPolishPromptDraft(cfg.llm.polish_system_prompt);
  };

  const persistConfig = async (
    updater: (prev: AppConfig) => AppConfig,
    feedback = "保存しました",
  ): Promise<AppConfig | null> => {
    const prev = config();
    if (!prev) return null;
    const next = updater(prev);
    setConfig(next);
    try {
      const saved = await saveConfig(next);
      setConfig(saved);
      flashSaved(feedback);
      return saved;
    } catch (err) {
      setConfig(prev);
      setErrorBanner(`設定の保存に失敗しました: ${String(err)}`);
      return null;
    }
  };

  const updateAsr = (patch: Partial<AsrConfig>, feedback?: string) =>
    persistConfig(
      (prev) => ({ ...prev, asr: { ...prev.asr, ...patch } }),
      feedback,
    );

  const updateLlm = (patch: Partial<LlmConfig>, feedback?: string) =>
    persistConfig(
      (prev) => ({ ...prev, llm: { ...prev.llm, ...patch } }),
      feedback,
    );

  const handleCancelCapture = async () => {
    setCapturingTarget(null);
    try {
      await cancelShortcutCapture();
    } catch (err) {
      setErrorBanner(`ショートカット入力の中止に失敗しました: ${String(err)}`);
    }
  };

  const selectTab = (next: SettingsTabId) => {
    userPickedTab = true;
    if (capturingTarget() !== null) {
      void handleCancelCapture();
    }
    setActiveTab(next);
  };

  onSettled(() => {
    let active = true;
    let unlistenSetup: (() => void) | undefined;
    let unlistenTab: (() => void) | undefined;
    let unlistenShortcut: (() => void) | undefined;
    let readyFallbackTimer: number | undefined;
    let readyRaf1: number | undefined;
    let readyRaf2: number | undefined;

    // Match native macOS window background to avoid a white/transparent flash before paint.
    const canvasBg = token("colors.surface.canvas");
    document.documentElement.style.backgroundColor = canvasBg;
    document.body.style.backgroundColor = canvasBg;

    const waitWindowLoaded =
      document.readyState === "complete"
        ? Promise.resolve()
        : new Promise<void>((resolve) => {
            window.addEventListener("load", () => resolve(), { once: true });
          });

    const setupSubPromise = subscribeSetupState((next) => {
      if (active) applySetupState(next);
    })
      .then((fn) => {
        if (active) unlistenSetup = fn;
        else fn();
      })
      .catch((err) => {
        console.error("Failed to subscribe setup state:", err);
      });

    const tabSubPromise = subscribeSettingsTab((tab) => {
      if (active) selectTab(tab);
    })
      .then((fn) => {
        if (active) unlistenTab = fn;
        else fn();
      })
      .catch((err) => {
        console.error("Failed to subscribe settings tab:", err);
      });

    const shortcutSubPromise = subscribeShortcutCaptured((payload) => {
      if (!active) return;
      setCapturingTarget(null);
      void persistConfig(
        (prev) => applyShortcutToConfig(prev, payload.target, payload.shortcut),
        "ショートカットを更新しました",
      );
    })
      .then((fn) => {
        if (active) unlistenShortcut = fn;
        else fn();
      })
      .catch((err) => {
        console.error("Failed to subscribe shortcut capture:", err);
      });

    const scheduleReady = () => {
      if (!active) return;
      // Force layout before signalling ready; fallback timer covers hidden-window rAF throttling on WKWebView.
      void document.body.offsetHeight;
      let notified = false;
      const fireReady = () => {
        if (!active || notified) return;
        notified = true;
        void notifySettingsWindowReady();
      };
      readyFallbackTimer = window.setTimeout(fireReady, 80);
      readyRaf1 = requestAnimationFrame(() => {
        readyRaf2 = requestAnimationFrame(() => {
          if (readyFallbackTimer !== undefined) {
            window.clearTimeout(readyFallbackTimer);
            readyFallbackTimer = undefined;
          }
          fireReady();
        });
      });
    };

    void Promise.all([
      fetchConfig(),
      fetchSetupState(),
      fetchSystemStatus(),
      fetchLaunchAtLogin(),
      waitWindowLoaded,
      document.fonts?.ready ?? Promise.resolve(),
      setupSubPromise,
      tabSubPromise,
      shortcutSubPromise,
    ])
      .then(([cfg, st, sys, loginStatus]) => {
        if (!active) return;
        setConfig(cfg);
        syncPromptDraftsFromConfig(cfg);
        applySetupState(st);
        setPermissions(sys.permissions);
        setLaunchAtLoginState(loginStatus);

        if (!userPickedTab) {
          if (st.needsDownload) {
            setActiveTab("models");
          } else if (hasMissingPermissions(sys.permissions)) {
            setActiveTab("permissions");
          }
        }
      })
      .catch((err) => {
        if (active) {
          setErrorBanner(`設定の読み込みに失敗しました: ${String(err)}`);
        }
      })
      .finally(() => {
        scheduleReady();
      });

    const handleWindowFocus = () => {
      if (!active) return;
      void Promise.all([
        fetchSetupState(),
        checkMacosPermissions(),
        fetchLaunchAtLogin(),
      ])
        .then(([st, perms, loginStatus]) => {
          if (!active) return;
          applySetupState(st);
          setPermissions(perms);
          setLaunchAtLoginState(loginStatus);
        })
        .catch(() => {});
    };
    window.addEventListener("focus", handleWindowFocus);

    return () => {
      active = false;
      window.removeEventListener("focus", handleWindowFocus);
      if (feedbackTimer !== undefined) window.clearTimeout(feedbackTimer);
      if (readyFallbackTimer !== undefined) {
        window.clearTimeout(readyFallbackTimer);
      }
      if (readyRaf1 !== undefined) cancelAnimationFrame(readyRaf1);
      if (readyRaf2 !== undefined) cancelAnimationFrame(readyRaf2);
      void cancelShortcutCapture().catch(() => {});
      unlistenSetup?.();
      unlistenTab?.();
      unlistenShortcut?.();
    };
  });

  const asrModels = createProjection<ModelCatalogItem[]>(
    () => setup.models.filter((m) => m.kind === "asr"),
    [],
  );
  const llmModels = createProjection<ModelCatalogItem[]>(
    () => setup.models.filter((m) => m.kind === "llm"),
    [],
  );

  const externalModels = createMemo<ExternalModelConfig[]>(
    () => config()?.external_models ?? [],
  );
  const externalAsrModels = createMemo<ExternalModelConfig[]>(() =>
    externalModels().filter((m) => m.kind === "asr"),
  );
  const externalLlmModels = createMemo<ExternalModelConfig[]>(() =>
    externalModels().filter((m) => m.kind === "llm"),
  );

  const isExternalModelActive = (ext: ExternalModelConfig): boolean => {
    const cfg = config();
    if (!cfg) return false;
    if (ext.kind === "asr") {
      return matchesExternalAsr(cfg.asr, ext);
    }
    const usedByPolish =
      cfg.llm.polish_dictation &&
      matchesExternalLlmBinding(resolvedLlmBinding(cfg.llm, "polish"), ext);
    const usedByEdit =
      cfg.llm.edit_enabled &&
      matchesExternalLlmBinding(resolvedLlmBinding(cfg.llm, "edit"), ext);
    return usedByPolish || usedByEdit;
  };

  const selectedAsrModelValue = createMemo<string>(() => {
    const cfg = config();
    if (!cfg) return "";
    if (cfg.asr.provider === "openai_compatible") {
      const matched = externalAsrModels().find((m) =>
        matchesExternalAsr(cfg.asr, m),
      );
      return matched ? `ext:${matched.id}` : "";
    }
    const matched =
      asrModels.find((m) => m.isActive) ??
      asrModels.find((m) => m.modelKey === cfg.asr.model) ??
      asrModels[0];
    return matched ? `local:${matched.id}` : "";
  });

  const selectedLlmValueFor = (mode: LlmTaskMode): string => {
    const cfg = config();
    if (!cfg) return "";
    const binding = resolvedLlmBinding(cfg.llm, mode);
    if (binding.provider === "openai_compatible") {
      const matched = externalLlmModels().find((m) =>
        matchesExternalLlmBinding(binding, m),
      );
      return matched ? `ext:${matched.id}` : "";
    }
    const matched =
      llmModels.find((m) => m.modelKey === binding.model) ?? llmModels[0];
    return matched ? `local:${matched.id}` : "";
  };

  const selectedPolishModelValue = createMemo(() =>
    selectedLlmValueFor("polish"),
  );
  const selectedEditModelValue = createMemo(() => selectedLlmValueFor("edit"));

  const isLlmModeReady = (mode: LlmTaskMode): boolean => {
    const cfg = config();
    if (!cfg) return false;
    const binding = resolvedLlmBinding(cfg.llm, mode);
    if (binding.provider === "openai_compatible") {
      return (
        binding.endpoint.trim().length > 0 && binding.model.trim().length > 0
      );
    }
    const matched =
      llmModels.find((m) => m.modelKey === binding.model) ?? llmModels[0];
    return matched ? matched.status === "ready" : false;
  };

  const polishModelReady = createMemo(() => isLlmModeReady("polish"));
  const editModelReady = createMemo(() => isLlmModeReady("edit"));

  const hasAnyAvailableLlm = createMemo(
    () =>
      llmModels.some((m) => m.status === "ready") ||
      externalLlmModels().length > 0,
  );

  const permissionsMissing = createMemo(() =>
    hasMissingPermissions(permissions()),
  );

  const editPromptDirty = createMemo(() => {
    const cfg = config();
    return cfg !== null && editPromptDraft() !== cfg.llm.edit_system_prompt;
  });

  const polishPromptDirty = createMemo(() => {
    const cfg = config();
    return cfg !== null && polishPromptDraft() !== cfg.llm.polish_system_prompt;
  });

  const refreshSetupStateBestEffort = async () => {
    try {
      applySetupState(await fetchSetupState());
    } catch {
      // Setup event listener also pushes updates.
    }
  };

  const handleActivateLocalAsrModel = async (modelId: string) => {
    setErrorBanner(null);
    setBusyModelId(modelId);
    try {
      const saved = await activateModel(modelId);
      setConfig(saved);
      await refreshSetupStateBestEffort();
      flashSaved("音声認識モデルを切り替えました");
    } catch (err) {
      setErrorBanner(`モデルの切り替えに失敗しました: ${String(err)}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const handleSelectAsrModel = async (value: string) => {
    if (!value || value === selectedAsrModelValue()) return;
    if (value.startsWith("local:")) {
      await handleActivateLocalAsrModel(value.slice("local:".length));
      return;
    }
    if (value.startsWith("ext:")) {
      const id = value.slice("ext:".length);
      const ext = externalAsrModels().find((m) => m.id === id);
      if (!ext) return;
      const saved = await updateAsr(
        {
          provider: "openai_compatible",
          external_model_id: ext.id,
          endpoint: ext.endpoint,
          model: ext.model,
          api_key: ext.api_key,
        },
        "音声認識モデルを切り替えました",
      );
      if (saved) await refreshSetupStateBestEffort();
    }
  };

  const handleSelectLlmModel = async (mode: LlmTaskMode, value: string) => {
    const current =
      mode === "polish" ? selectedPolishModelValue() : selectedEditModelValue();
    if (!value || value === current) return;

    let binding: LlmModelBinding | null = null;
    if (value.startsWith("local:")) {
      const id = value.slice("local:".length);
      const local = llmModels.find((m) => m.id === id);
      if (!local || local.status !== "ready") return;
      binding = {
        provider: "embedded_llama_cpp",
        model: local.modelKey,
        endpoint: "",
        api_key: null,
        external_model_id: null,
      };
    } else if (value.startsWith("ext:")) {
      const id = value.slice("ext:".length);
      const ext = externalLlmModels().find((m) => m.id === id);
      if (!ext) return;
      binding = {
        provider: "openai_compatible",
        model: ext.model,
        endpoint: ext.endpoint,
        api_key: ext.api_key,
        external_model_id: ext.id,
      };
    }
    if (!binding) return;

    const patch =
      mode === "polish" ? { polish_model: binding } : { edit_model: binding };
    const saved = await updateLlm(patch, "LLM モデルを切り替えました");
    if (saved) await refreshSetupStateBestEffort();
  };

  const handleSaveExternalModel = async (
    input: ExternalModelInput,
  ): Promise<boolean> => {
    const endpoint = input.endpoint.trim();
    const model = input.model.trim();
    if (!endpoint || !model) {
      setErrorBanner("エンドポイントとモデル名を入力してください");
      return false;
    }
    const name = input.name.trim() || model;
    const apiKey = input.apiKey.trim() ? input.apiKey.trim() : null;
    const isEdit = Boolean(input.id);
    const id = input.id ?? createExternalModelId();
    const entry: ExternalModelConfig = {
      id,
      kind: input.kind,
      name,
      endpoint,
      model,
      api_key: apiKey,
    };

    const saved = await persistConfig(
      (prev) => {
        const list = prev.external_models ?? [];
        const nextList = isEdit
          ? list.map((item) => (item.id === id ? entry : item))
          : [...list, entry];
        let nextAsr = prev.asr;
        let nextLlm = prev.llm;
        if (
          isEdit &&
          entry.kind === "asr" &&
          matchesExternalAsr(prev.asr, entry)
        ) {
          nextAsr = {
            ...prev.asr,
            external_model_id: entry.id,
            endpoint: entry.endpoint,
            model: entry.model,
            api_key: entry.api_key,
          };
        }
        if (isEdit && entry.kind === "llm") {
          const topBinding: LlmModelBinding = {
            provider: prev.llm.provider,
            model: prev.llm.model,
            endpoint: prev.llm.endpoint,
            api_key: prev.llm.api_key,
            external_model_id: prev.llm.external_model_id,
          };
          const syncedTop = syncBindingWithExternal(topBinding, entry);
          nextLlm = {
            ...prev.llm,
            ...(syncedTop && syncedTop !== topBinding
              ? {
                  external_model_id: syncedTop.external_model_id,
                  endpoint: syncedTop.endpoint,
                  model: syncedTop.model,
                  api_key: syncedTop.api_key,
                }
              : {}),
            polish_model: syncBindingWithExternal(prev.llm.polish_model, entry),
            edit_model: syncBindingWithExternal(prev.llm.edit_model, entry),
          };
        }
        return {
          ...prev,
          asr: nextAsr,
          llm: nextLlm,
          external_models: nextList,
        };
      },
      isEdit
        ? "外部 API モデルを更新しました"
        : "外部 API モデルを追加しました",
    );

    if (saved) await refreshSetupStateBestEffort();
    return saved !== null;
  };

  const handleDeleteExternalModel = async (id: string) => {
    const target = externalModels().find((m) => m.id === id);
    if (!target) return;
    if (isExternalModelActive(target)) {
      setErrorBanner(
        "使用中のモデルは削除できません。先に別のモデルへ切り替えてください。",
      );
      return;
    }
    const saved = await persistConfig((prev) => {
      const nextLlm: LlmConfig = {
        ...prev.llm,
        polish_model:
          prev.llm.polish_model &&
          matchesExternalLlmBinding(prev.llm.polish_model, target)
            ? null
            : prev.llm.polish_model,
        edit_model:
          prev.llm.edit_model &&
          matchesExternalLlmBinding(prev.llm.edit_model, target)
            ? null
            : prev.llm.edit_model,
      };
      return {
        ...prev,
        llm: nextLlm,
        external_models: (prev.external_models ?? []).filter(
          (m) => m.id !== id,
        ),
      };
    }, "外部 API モデルを削除しました");
    if (saved) await refreshSetupStateBestEffort();
  };

  const handleStartCapture = async (target: ShortcutTarget) => {
    setErrorBanner(null);
    setCapturingTarget(target);
    try {
      await startShortcutCapture(target);
    } catch (err) {
      setCapturingTarget(null);
      setErrorBanner(`ショートカット入力を開始できませんでした: ${String(err)}`);
    }
  };

  const handleResetShortcut = (target: ShortcutTarget) => {
    if (capturingTarget() === target) {
      void handleCancelCapture();
    }
    void persistConfig(
      (prev) =>
        applyShortcutToConfig(prev, target, defaultShortcutFor(target)),
      "ショートカットを初期化しました",
    );
  };

  const handleDownloadRequired = async () => {
    setErrorBanner(null);
    try {
      applySetupState(await startModelDownload());
    } catch (err) {
      setErrorBanner(`ダウンロードを開始できませんでした: ${String(err)}`);
    }
  };

  const handleDownloadModel = async (modelId: string) => {
    setErrorBanner(null);
    try {
      applySetupState(await downloadModel(modelId));
    } catch (err) {
      setErrorBanner(`ダウンロードを開始できませんでした: ${String(err)}`);
    }
  };

  const handleCancelDownload = async (modelId: string) => {
    setErrorBanner(null);
    try {
      applySetupState(await cancelModelDownload(modelId));
      flashSaved("ダウンロードをキャンセルしました");
    } catch (err) {
      setErrorBanner(`キャンセルに失敗しました: ${String(err)}`);
    }
  };

  const handleDeleteModel = async (modelId: string, isPartial: boolean) => {
    setErrorBanner(null);
    setBusyModelId(modelId);
    try {
      applySetupState(await deleteModel(modelId));
      flashSaved(
        isPartial ? "一時ファイルを破棄しました" : "モデルを削除しました",
      );
    } catch (err) {
      setErrorBanner(`削除に失敗しました: ${String(err)}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const handleToggleLaunchAtLogin = async (enabled: boolean) => {
    setErrorBanner(null);
    setLaunchAtLoginBusy(true);
    try {
      const next = await setLaunchAtLogin(enabled);
      setLaunchAtLoginState(next);
      if (next === "requires_approval") {
        flashSaved("システム設定の「ログイン項目」で許可してください");
      } else {
        flashSaved(
          next === "enabled"
            ? "自動起動を有効にしました"
            : "自動起動を無効にしました",
        );
      }
    } catch (err) {
      setErrorBanner(`自動起動の設定に失敗しました: ${String(err)}`);
      try {
        setLaunchAtLoginState(await fetchLaunchAtLogin());
      } catch {
        // Ignore secondary refresh error.
      }
    } finally {
      setLaunchAtLoginBusy(false);
    }
  };

  const handleRefreshPermissions = async () => {
    setErrorBanner(null);
    try {
      const sys = await fetchSystemStatus();
      setPermissions(sys.permissions);
      flashSaved("権限状態を再確認しました");
    } catch (err) {
      setErrorBanner(`権限状態の確認に失敗しました: ${String(err)}`);
    }
  };

  const handleOpenPermissionSettings = async (section: PermissionSection) => {
    setErrorBanner(null);
    try {
      await openMacosPermissionSettings(section);
    } catch (err) {
      setErrorBanner(`システム設定を開けませんでした: ${String(err)}`);
    }
  };

  const handleOpenConfigFile = async () => {
    setErrorBanner(null);
    try {
      await openConfigFile();
    } catch (err) {
      setErrorBanner(`config.json を開けませんでした: ${String(err)}`);
    }
  };

  const handleOpenModelsDir = async () => {
    setErrorBanner(null);
    try {
      await openModelsDir();
    } catch (err) {
      setErrorBanner(`モデルフォルダを開けませんでした: ${String(err)}`);
    }
  };

  const handleSavePrompt = async (kind: LlmTaskMode) => {
    if (kind === "edit") {
      const saved = await updateLlm(
        { edit_system_prompt: editPromptDraft() },
        "編集プロンプトを保存しました",
      );
      if (saved) setEditPromptDraft(saved.llm.edit_system_prompt);
    } else {
      const saved = await updateLlm(
        { polish_system_prompt: polishPromptDraft() },
        "整形プロンプトを保存しました",
      );
      if (saved) setPolishPromptDraft(saved.llm.polish_system_prompt);
    }
  };

  const handleDiscardPrompt = (kind: LlmTaskMode) => {
    const cfg = config();
    if (!cfg) return;
    if (kind === "edit") {
      setEditPromptDraft(cfg.llm.edit_system_prompt);
    } else {
      setPolishPromptDraft(cfg.llm.polish_system_prompt);
    }
  };

  const handleResetPrompt = async (kind: LlmTaskMode) => {
    setErrorBanner(null);
    try {
      const defaults = await fetchDefaultConfig();
      if (kind === "edit") {
        setEditPromptDraft(defaults.llm.edit_system_prompt);
      } else {
        setPolishPromptDraft(defaults.llm.polish_system_prompt);
      }
    } catch (err) {
      setErrorBanner(`初期プロンプトの取得に失敗しました: ${String(err)}`);
    }
  };

  return {
    activeTab,
    selectTab,
    config,
    setup,
    asrModels,
    llmModels,
    externalModels,
    externalAsrModels,
    externalLlmModels,
    selectedAsrModelValue,
    selectedPolishModelValue,
    selectedEditModelValue,
    polishModelReady,
    editModelReady,
    isExternalModelActive,
    hasAnyAvailableLlm,
    permissions,
    permissionsMissing,
    launchAtLogin,
    launchAtLoginBusy,
    saveFeedback,
    errorBanner,
    editPromptDraft,
    setEditPromptDraft,
    editPromptDirty,
    polishPromptDraft,
    setPolishPromptDraft,
    polishPromptDirty,
    capturingTarget,
    busyModelId,
    persistConfig,
    updateAsr,
    updateLlm,
    handleSelectAsrModel,
    handleSelectLlmModel,
    handleSaveExternalModel,
    handleDeleteExternalModel,
    handleStartCapture,
    handleCancelCapture,
    handleResetShortcut,
    handleDownloadRequired,
    handleDownloadModel,
    handleCancelDownload,
    handleDeleteModel,
    handleToggleLaunchAtLogin,
    handleRefreshPermissions,
    handleOpenPermissionSettings,
    handleOpenConfigFile,
    handleOpenModelsDir,
    handleSavePrompt,
    handleDiscardPrompt,
    handleResetPrompt,
  };
}

export type SettingsController = ReturnType<typeof useSettingsController>;
