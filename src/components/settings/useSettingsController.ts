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
  fetchSetupState,
  fetchSystemStatus,
  notifySettingsWindowReady,
  openConfigFile,
  openMacosPermissionSettings,
  openModelsDir,
  saveConfig,
  startModelDownload,
  startShortcutCapture,
  subscribeSettingsTab,
  subscribeSetupState,
  subscribeShortcutCaptured,
} from "../../lib/tauri.ts";
import {
  INITIAL_SETUP_STATE,
  type AppConfig,
  type LlmConfig,
  type ModelCatalogItem,
  type PermissionSection,
  type PermissionStatus,
  type SettingsTabId,
  type SetupState,
  type ShortcutConfig,
  type ShortcutTarget,
} from "../../types/index.ts";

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
  const [saveFeedback, setSaveFeedback] = createSignal<string | null>(null);
  const [errorBanner, setErrorBanner] = createSignal<string | null>(null);
  const [editPromptDraft, setEditPromptDraft] = createSignal("");
  const [polishPromptDraft, setPolishPromptDraft] = createSignal("");
  const [capturingTarget, setCapturingTarget] =
    createSignal<ShortcutTarget | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = createSignal<string | null>(
    null,
  );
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

  const syncDraftsFromConfig = (cfg: AppConfig) => {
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
    setConfirmDeleteId(null);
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
      waitWindowLoaded,
      document.fonts?.ready ?? Promise.resolve(),
      setupSubPromise,
      tabSubPromise,
      shortcutSubPromise,
    ])
      .then(([cfg, st, sys]) => {
        if (!active) return;
        setConfig(cfg);
        syncDraftsFromConfig(cfg);
        applySetupState(st);
        setPermissions(sys.permissions);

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
      void Promise.all([fetchSetupState(), checkMacosPermissions()])
        .then(([st, perms]) => {
          if (!active) return;
          applySetupState(st);
          setPermissions(perms);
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
  const modelGroups = [
    { id: "asr", title: "音声認識", models: asrModels },
    { id: "llm", title: "AI", models: llmModels },
  ];

  const permissionsMissing = createMemo(() =>
    hasMissingPermissions(permissions()),
  );

  const promptsDirty = createMemo(() => {
    const cfg = config();
    if (!cfg) return false;
    return (
      editPromptDraft() !== cfg.llm.edit_system_prompt ||
      polishPromptDraft() !== cfg.llm.polish_system_prompt
    );
  });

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
    setConfirmDeleteId(null);
    try {
      applySetupState(await startModelDownload());
    } catch (err) {
      setErrorBanner(`ダウンロードを開始できませんでした: ${String(err)}`);
    }
  };

  const handleDownloadModel = async (modelId: string) => {
    setErrorBanner(null);
    setConfirmDeleteId(null);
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
    setConfirmDeleteId(null);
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

  const handleActivateModel = async (modelId: string) => {
    setErrorBanner(null);
    setConfirmDeleteId(null);
    setBusyModelId(modelId);
    try {
      const saved = await activateModel(modelId);
      setConfig(saved);
      applySetupState(await fetchSetupState());
      flashSaved("使用モデルを切り替えました");
    } catch (err) {
      setErrorBanner(`モデルの切り替えに失敗しました: ${String(err)}`);
    } finally {
      setBusyModelId(null);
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

  const handleSavePrompts = async () => {
    const saved = await updateLlm(
      {
        edit_system_prompt: editPromptDraft(),
        polish_system_prompt: polishPromptDraft(),
      },
      "プロンプトを保存しました",
    );
    if (saved) syncDraftsFromConfig(saved);
  };

  const handleResetPrompt = async (kind: "edit" | "polish") => {
    setErrorBanner(null);
    try {
      const defaults = await fetchDefaultConfig();
      if (kind === "edit") {
        const saved = await updateLlm(
          { edit_system_prompt: defaults.llm.edit_system_prompt },
          "編集プロンプトを初期化しました",
        );
        if (saved) setEditPromptDraft(saved.llm.edit_system_prompt);
      } else {
        const saved = await updateLlm(
          { polish_system_prompt: defaults.llm.polish_system_prompt },
          "整形プロンプトを初期化しました",
        );
        if (saved) setPolishPromptDraft(saved.llm.polish_system_prompt);
      }
    } catch (err) {
      setErrorBanner(`プロンプトの初期化に失敗しました: ${String(err)}`);
    }
  };

  return {
    activeTab,
    selectTab,
    config,
    setup,
    modelGroups,
    permissions,
    permissionsMissing,
    saveFeedback,
    errorBanner,
    editPromptDraft,
    setEditPromptDraft,
    polishPromptDraft,
    setPolishPromptDraft,
    promptsDirty,
    capturingTarget,
    confirmDeleteId,
    setConfirmDeleteId,
    busyModelId,
    persistConfig,
    updateLlm,
    handleStartCapture,
    handleCancelCapture,
    handleResetShortcut,
    handleDownloadRequired,
    handleDownloadModel,
    handleCancelDownload,
    handleDeleteModel,
    handleActivateModel,
    handleRefreshPermissions,
    handleOpenPermissionSettings,
    handleOpenConfigFile,
    handleOpenModelsDir,
    handleSavePrompts,
    handleResetPrompt,
  };
}

export type SettingsController = ReturnType<typeof useSettingsController>;
