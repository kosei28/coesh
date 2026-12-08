import type { JSX } from "@solidjs/web";
import { Button } from "@ui-sdk/solid/button";
import {
  NumberInput,
  NumberInputControl,
  NumberInputDecrement,
  NumberInputGroup,
  NumberInputIncrement,
} from "@ui-sdk/solid/number-input";
import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import {
  SegmentedControl,
  SegmentedControlItem,
} from "@ui-sdk/solid/segmented-control";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectItemIndicator,
  SelectItemText,
  SelectList,
  SelectTrigger,
  SelectValue,
} from "@ui-sdk/solid/select";
import { Switch as UiSwitch, SwitchThumb } from "@ui-sdk/solid/switch";
import { Tabs, TabsList, TabsPanel, TabsTab } from "@ui-sdk/solid/tabs";
import { Textarea } from "@ui-sdk/solid/textarea";
import { createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { css } from "../../styled-system/css";
import {
  cancelShortcutCapture,
  checkMacosPermissions,
  fetchConfig,
  fetchDefaultConfig,
  fetchSetupState,
  fetchSystemStatus,
  openConfigFile,
  openMacosPermissionSettings,
  saveConfig,
  startModelDownload,
  startShortcutCapture,
  subscribeSetupState,
  subscribeSettingsTab,
  subscribeShortcutCaptured,
} from "../lib/tauri.ts";
import {
  INITIAL_SETUP_STATE,
  type AppConfig,
  type ModelDownloadItem,
  type ModifierKey,
  type PermissionStatus,
  type SettingsTabId,
  type SetupState,
  type ShortcutConfig,
  type ShortcutTarget,
  type SystemStatus,
} from "../types/hud.ts";

const DEFAULT_PTT_SHORTCUT: ShortcutConfig = {
  kind: "modifier_only",
  modifier: "right_option",
};
const DEFAULT_CONFIRM_SHORTCUT: ShortcutConfig = {
  kind: "key_combo",
  keycode: 36,
  modifiers: [],
};
const DEFAULT_CANCEL_SHORTCUT: ShortcutConfig = {
  kind: "key_combo",
  keycode: 53,
  modifiers: [],
};

const MODIFIER_DISPLAY: Record<ModifierKey, string> = {
  left_option: "左 ⌥ Option",
  right_option: "右 ⌥ Option",
  left_command: "左 ⌘ Command",
  right_command: "右 ⌘ Command",
  left_control: "左 ⌃ Control",
  right_control: "右 ⌃ Control",
  left_shift: "左 ⇧ Shift",
  right_shift: "右 ⇧ Shift",
  fn: "Fn / Globe",
};

const MODIFIER_COMBO_SYMBOL: Record<ModifierKey, string> = {
  left_option: "⌥",
  right_option: "⌥",
  left_command: "⌘",
  right_command: "⌘",
  left_control: "⌃",
  right_control: "⌃",
  left_shift: "⇧",
  right_shift: "⇧",
  fn: "Fn",
};

const KEYCODE_LABELS: Record<number, string> = {
  0: "A",
  1: "S",
  2: "D",
  3: "F",
  4: "H",
  5: "G",
  6: "Z",
  7: "X",
  8: "C",
  9: "V",
  11: "B",
  12: "Q",
  13: "W",
  14: "E",
  15: "R",
  16: "Y",
  17: "T",
  18: "1",
  19: "2",
  20: "3",
  21: "4",
  22: "6",
  23: "5",
  24: "=",
  25: "9",
  26: "7",
  27: "-",
  28: "8",
  29: "0",
  30: "]",
  31: "O",
  32: "U",
  33: "[",
  34: "I",
  35: "P",
  36: "Return",
  37: "L",
  38: "J",
  39: "'",
  40: "K",
  41: ";",
  42: "\\",
  43: ",",
  44: "/",
  45: "N",
  46: "M",
  47: ".",
  48: "Tab",
  49: "Space",
  50: "`",
  51: "Delete",
  53: "Esc",
  65: "Keypad .",
  67: "Keypad *",
  69: "Keypad +",
  71: "Clear",
  75: "Keypad /",
  76: "Enter",
  78: "Keypad -",
  81: "Keypad =",
  82: "Keypad 0",
  83: "Keypad 1",
  84: "Keypad 2",
  85: "Keypad 3",
  86: "Keypad 4",
  87: "Keypad 5",
  88: "Keypad 6",
  89: "Keypad 7",
  91: "Keypad 8",
  92: "Keypad 9",
  93: "¥",
  94: "_",
  96: "F5",
  97: "F6",
  98: "F7",
  99: "F3",
  100: "F8",
  101: "F9",
  102: "英数",
  103: "F11",
  104: "かな",
  105: "F13",
  107: "F14",
  109: "F10",
  111: "F12",
  113: "F15",
  114: "Help",
  115: "Home",
  116: "PageUp",
  117: "FwdDel",
  118: "F4",
  119: "End",
  120: "F2",
  121: "PageDown",
  122: "F1",
  123: "←",
  124: "→",
  125: "↓",
  126: "↑",
};

/** All 14 languages officially supported by CohereLabs/cohere-transcribe-2.0-nano (+ auto-detect). */
const ASR_LANGUAGE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "auto", label: "自動検出" },
  { value: "ja", label: "日本語 (ja)" },
  { value: "en", label: "English — 英語 (en)" },
  { value: "zh", label: "中文 — 中国語 (zh)" },
  { value: "ko", label: "한국어 — 韓国語 (ko)" },
  { value: "de", label: "Deutsch — ドイツ語 (de)" },
  { value: "es", label: "Español — スペイン語 (es)" },
  { value: "fr", label: "Français — フランス語 (fr)" },
  { value: "it", label: "Italiano — イタリア語 (it)" },
  { value: "pt", label: "Português — ポルトガル語 (pt)" },
  { value: "nl", label: "Nederlands — オランダ語 (nl)" },
  { value: "pl", label: "Polski — ポーランド語 (pl)" },
  { value: "el", label: "Ελληνικά — ギリシャ語 (el)" },
  { value: "vi", label: "Tiếng Việt — ベトナム語 (vi)" },
  { value: "ar", label: "العربية — アラビア語 (ar)" },
];

const BUDGET_PRESETS: Array<{ value: string; num: number; label: string }> = [
  { value: "128", num: 128, label: "128" },
  { value: "256", num: 256, label: "256" },
  { value: "512", num: 512, label: "512" },
  { value: "0", num: 0, label: "無制限" },
];

function formatShortcut(sc: ShortcutConfig): string {
  if (sc.kind === "modifier_only") {
    return MODIFIER_DISPLAY[sc.modifier] ?? sc.modifier;
  }
  const parts = sc.modifiers.map((m) => MODIFIER_COMBO_SYMBOL[m] ?? m);
  parts.push(KEYCODE_LABELS[sc.keycode] ?? `Key(${sc.keycode})`);
  return parts.join(" + ");
}

function shortcutsEqual(a: ShortcutConfig, b: ShortcutConfig): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === "modifier_only" && b.kind === "modifier_only") {
    return a.modifier === b.modifier;
  }
  if (a.kind === "key_combo" && b.kind === "key_combo") {
    return (
      a.keycode === b.keycode &&
      a.modifiers.length === b.modifiers.length &&
      a.modifiers.every((m, idx) => m === b.modifiers[idx])
    );
  }
  return false;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
  }
  return `${Math.round(bytes / 1024)} KB`;
}

function modelStatusLabel(item: ModelDownloadItem): string {
  switch (item.status) {
    case "ready":
      return "準備完了";
    case "downloading": {
      const pct =
        item.totalBytes > 0
          ? Math.min(
              100,
              Math.round((item.downloadedBytes / item.totalBytes) * 100),
            )
          : 0;
      const speed =
        item.speedBps > 0
          ? ` ・ ${(item.speedBps / (1024 * 1024)).toFixed(1)} MB/s`
          : "";
      return `${pct}%  ${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)}${speed}`;
    }
    case "verifying":
      return "検証中…";
    case "error":
      return "中断";
    default:
      return item.downloadedBytes > 0
        ? `途中まで取得済み (${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)})`
        : `約 ${formatBytes(item.totalBytes)}`;
  }
}

/* ---------- Minimal crisp nav icons (15×15) ---------- */

function NavIcon(props: { id: SettingsTabId }) {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="1.8"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      style={{ "flex-shrink": "0", opacity: 0.85 }}
    >
      <Show when={props.id === "general"}>
        <line x1="4" y1="7" x2="20" y2="7" />
        <circle cx="9" cy="7" r="2" fill="currentColor" stroke="none" />
        <line x1="4" y1="17" x2="20" y2="17" />
        <circle cx="15" cy="17" r="2" fill="currentColor" stroke="none" />
      </Show>
      <Show when={props.id === "voice"}>
        <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
        <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
        <line x1="12" y1="19" x2="12" y2="22" />
      </Show>
      <Show when={props.id === "models"}>
        <path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z" />
        <path d="m3.3 7 8.7 5 8.7-5" />
        <path d="M12 22V12" />
      </Show>
      <Show when={props.id === "permissions"}>
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
        <path d="m9 12 2 2 4-4" />
      </Show>
    </svg>
  );
}

/* ---------- Borderless macOS grouped list primitives ---------- */

function SectionGroup(props: {
  title?: string;
  caption?: string;
  action?: JSX.Element;
  children: JSX.Element;
}) {
  return (
    <section
      class={css({
        display: "flex",
        flexDirection: "column",
        gap: "8px",
      })}
    >
      <Show when={props.title || props.action}>
        <div
          class={css({
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "0 4px",
          })}
        >
          <Show when={props.title}>
            <h2
              class={css({
                fontSize: "12px",
                fontWeight: "600",
                letterSpacing: "0.01em",
                color: "fg.muted",
                margin: 0,
              })}
            >
              {props.title}
            </h2>
          </Show>
          {props.action}
        </div>
      </Show>

      <div
        class={css({
          borderRadius: "12px",
          bg: "rgba(255, 255, 255, 0.04)",
          overflow: "hidden",
        })}
      >
        {props.children}
      </div>

      <Show when={props.caption}>
        <p
          class={css({
            fontSize: "11.5px",
            lineHeight: "1.5",
            color: "fg.subtle",
            padding: "0 4px",
            margin: 0,
          })}
        >
          {props.caption}
        </p>
      </Show>
    </section>
  );
}

function RowDivider() {
  return (
    <div
      aria-hidden="true"
      class={css({
        height: "1px",
        margin: "0 16px",
        bg: "rgba(255, 255, 255, 0.055)",
      })}
    />
  );
}

function SettingRow(props: {
  title: string;
  description?: string;
  disabled?: boolean;
  right: JSX.Element;
}) {
  return (
    <div
      class={css({
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "16px",
        padding: "12px 16px",
        minHeight: "52px",
      })}
      style={{ opacity: props.disabled ? 0.45 : 1 }}
    >
      <div
        class={css({
          display: "flex",
          flexDirection: "column",
          gap: "2px",
          minWidth: 0,
        })}
      >
        <span
          class={css({
            fontSize: "13px",
            fontWeight: "500",
            color: "fg.primary",
          })}
        >
          {props.title}
        </span>
        <Show when={props.description}>
          <span
            class={css({
              fontSize: "11.5px",
              lineHeight: "1.45",
              color: "fg.subtle",
            })}
          >
            {props.description}
          </span>
        </Show>
      </div>
      <div
        class={css({
          display: "flex",
          alignItems: "center",
          gap: "8px",
          flexShrink: 0,
        })}
      >
        {props.right}
      </div>
    </div>
  );
}

function ToggleSwitch(props: {
  label: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <UiSwitch
      checked={props.checked}
      disabled={props.disabled}
      onCheckedChange={(next) => props.onChange(next)}
      aria-label={props.label}
      class={css({
        width: "36px",
        height: "20px",
        borderRadius: "pill",
        padding: "2px",
        display: "inline-flex",
        alignItems: "center",
        flexShrink: 0,
        border: "none",
        cursor: "pointer",
        transition: "background-color 140ms ease",
        _disabled: { cursor: "not-allowed" },
      })}
      style={{
        "background-color": props.checked
          ? "#4A74C9"
          : "rgba(255, 255, 255, 0.14)",
      }}
    >
      <SwitchThumb
        class={css({
          width: "16px",
          height: "16px",
          borderRadius: "pill",
          bg: "#F1F5F9",
          display: "block",
          transition: "transform 140ms ease",
        })}
        style={{
          transform: props.checked ? "translateX(16px)" : "translateX(0px)",
        }}
      />
    </UiSwitch>
  );
}

function PermissionBadge(props: { granted: boolean }) {
  return (
    <span
      class={css({
        fontSize: "11px",
        fontWeight: "600",
        padding: "3px 9px",
        borderRadius: "pill",
      })}
      style={{
        "background-color": props.granted
          ? "rgba(52, 211, 153, 0.12)"
          : "rgba(248, 113, 113, 0.14)",
        color: props.granted ? "#6EE7B7" : "#FCA5A5",
      }}
    >
      {props.granted ? "許可済み" : "未許可"}
    </span>
  );
}

const tonalButtonClass = css({
  padding: "6px 12px",
  borderRadius: "8px",
  bg: "rgba(255, 255, 255, 0.08)",
  color: "fg.primary",
  border: "none",
  fontSize: "12px",
  fontWeight: "500",
  cursor: "pointer",
  transition: "background-color 120ms ease",
  _hover: { bg: "rgba(255, 255, 255, 0.13)" },
  _disabled: { opacity: 0.45, cursor: "not-allowed" },
});

const primaryButtonClass = css({
  padding: "7px 14px",
  borderRadius: "8px",
  bg: "fg.primary",
  color: "#0F1218",
  border: "none",
  fontSize: "12px",
  fontWeight: "600",
  cursor: "pointer",
  transition: "opacity 120ms ease",
  _hover: { opacity: 0.9 },
  _disabled: { opacity: 0.45, cursor: "not-allowed" },
});

const ghostButtonClass = css({
  padding: "5px 8px",
  borderRadius: "7px",
  bg: "transparent",
  color: "fg.subtle",
  border: "none",
  fontSize: "11.5px",
  fontWeight: "500",
  cursor: "pointer",
  transition: "color 120ms ease, background-color 120ms ease",
  _hover: { color: "fg.primary", bg: "rgba(255, 255, 255, 0.06)" },
});

const numberStepperBtnClass = css({
  width: "24px",
  height: "26px",
  border: "none",
  bg: "transparent",
  color: "fg.muted",
  fontSize: "13px",
  lineHeight: "1",
  cursor: "pointer",
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  transition: "color 120ms ease, background-color 120ms ease",
  _hover: { color: "fg.primary", bg: "rgba(255, 255, 255, 0.07)" },
  _disabled: { opacity: 0.35, cursor: "not-allowed" },
});

export function SettingsWindow() {
  const [activeTab, setActiveTab] = createSignal<SettingsTabId>("general");
  const [config, setConfig] = createSignal<AppConfig | null>(null);
  const [setup, setSetup] = createSignal<SetupState>(INITIAL_SETUP_STATE);
  const [status, setStatus] = createSignal<SystemStatus | null>(null);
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
  ) => {
    const prev = config();
    if (!prev) return;
    const next = updater(prev);
    setConfig(next);
    try {
      const saved = await saveConfig(next);
      setConfig(saved);
      syncDraftsFromConfig(saved);
      flashSaved(feedback);
    } catch (err) {
      setConfig(prev);
      setErrorBanner(`設定の保存に失敗しました: ${String(err)}`);
    }
  };

  onSettled(() => {
    let active = true;
    let unlistenSetup: (() => void) | undefined;
    let unlistenTab: (() => void) | undefined;
    let unlistenShortcut: (() => void) | undefined;

    void Promise.all([
      fetchConfig(),
      fetchSetupState(),
      fetchSystemStatus(),
    ]).then(([cfg, st, sys]) => {
      if (!active) return;
      setConfig(cfg);
      syncDraftsFromConfig(cfg);
      setSetup(st);
      setStatus(sys);
      setPermissions(sys.permissions);

      if (!userPickedTab) {
        if (st.needsDownload) {
          setActiveTab("models");
        } else if (
          !sys.permissions.accessibility ||
          !sys.permissions.input_monitoring ||
          !sys.permissions.microphone
        ) {
          setActiveTab("permissions");
        }
      }
    });

    void subscribeSetupState((next) => {
      if (active) setSetup(next);
    }).then((fn) => {
      if (active) unlistenSetup = fn;
      else fn();
    });

    void subscribeSettingsTab((tab) => {
      if (active) {
        setActiveTab(tab);
      }
    }).then((fn) => {
      if (active) unlistenTab = fn;
      else fn();
    });

    void subscribeShortcutCaptured((payload) => {
      if (!active) return;
      setCapturingTarget(null);
      void persistConfig((prev) => {
        if (payload.target === "push_to_talk") {
          return { ...prev, shortcut: payload.shortcut };
        }
        if (payload.target === "confirm") {
          return { ...prev, confirm_shortcut: payload.shortcut };
        }
        return { ...prev, cancel_shortcut: payload.shortcut };
      }, "ショートカットを更新しました");
    }).then((fn) => {
      if (active) unlistenShortcut = fn;
      else fn();
    });

    return () => {
      active = false;
      if (feedbackTimer !== undefined) {
        window.clearTimeout(feedbackTimer);
      }
      void cancelShortcutCapture();
      unlistenSetup?.();
      unlistenTab?.();
      unlistenShortcut?.();
    };
  });

  const isDownloading = createMemo(
    () => setup().phase === "downloading" || setup().phase === "loading",
  );
  const modelsReady = createMemo(
    () => setup().phase === "ready" && !setup().needsDownload,
  );
  const remainingBytes = createMemo(() =>
    setup()
      .models.filter((m) => m.status !== "ready")
      .reduce((acc, m) => acc + Math.max(0, m.totalBytes - m.downloadedBytes), 0),
  );
  const permissionsMissing = createMemo(
    () =>
      !permissions().accessibility ||
      !permissions().input_monitoring ||
      !permissions().microphone,
  );

  const handleStartCapture = async (target: ShortcutTarget) => {
    setCapturingTarget(target);
    await startShortcutCapture(target);
  };

  const handleCancelCapture = async () => {
    setCapturingTarget(null);
    await cancelShortcutCapture();
  };

  const handleResetShortcut = (target: ShortcutTarget) => {
    if (capturingTarget() === target) {
      void handleCancelCapture();
    }
    void persistConfig((prev) => {
      if (target === "push_to_talk") {
        return { ...prev, shortcut: DEFAULT_PTT_SHORTCUT };
      }
      if (target === "confirm") {
        return { ...prev, confirm_shortcut: DEFAULT_CONFIRM_SHORTCUT };
      }
      return { ...prev, cancel_shortcut: DEFAULT_CANCEL_SHORTCUT };
    }, "ショートカットを初期化しました");
  };

  const handleDownload = async () => {
    setErrorBanner(null);
    const next = await startModelDownload();
    setSetup(next);
  };

  const handleRefreshPermissions = async () => {
    const perms = await checkMacosPermissions();
    setPermissions(perms);
    const sys = await fetchSystemStatus();
    setStatus(sys);
    flashSaved("権限状態を再確認しました");
  };

  const handleSavePrompts = () => {
    void persistConfig(
      (prev) => ({
        ...prev,
        llm: {
          ...prev.llm,
          edit_system_prompt: editPromptDraft(),
          polish_system_prompt: polishPromptDraft(),
        },
      }),
      "プロンプトを保存しました",
    );
  };

  const handleResetPrompt = async (kind: "edit" | "polish") => {
    const defaults = await fetchDefaultConfig();
    if (kind === "edit") {
      setEditPromptDraft(defaults.llm.edit_system_prompt);
      await persistConfig(
        (prev) => ({
          ...prev,
          llm: {
            ...prev.llm,
            edit_system_prompt: defaults.llm.edit_system_prompt,
          },
        }),
        "編集プロンプトを初期化しました",
      );
    } else {
      setPolishPromptDraft(defaults.llm.polish_system_prompt);
      await persistConfig(
        (prev) => ({
          ...prev,
          llm: {
            ...prev.llm,
            polish_system_prompt: defaults.llm.polish_system_prompt,
          },
        }),
        "整形プロンプトを初期化しました",
      );
    }
  };

  const promptsDirty = createMemo(() => {
    const cfg = config();
    if (!cfg) return false;
    return (
      editPromptDraft() !== cfg.llm.edit_system_prompt ||
      polishPromptDraft() !== cfg.llm.polish_system_prompt
    );
  });

  const navItems: Array<{
    id: SettingsTabId;
    label: string;
    alert?: () => boolean;
  }> = [
    { id: "general", label: "一般" },
    { id: "voice", label: "音声・AI" },
    { id: "models", label: "モデル", alert: () => setup().needsDownload },
    { id: "permissions", label: "権限", alert: permissionsMissing },
  ];

  return (
    <Tabs
      value={activeTab()}
      orientation="vertical"
      onValueChange={(next) => {
        if (next) {
          userPickedTab = true;
          if (capturingTarget() !== null) {
            void handleCancelCapture();
          }
          setActiveTab(next as SettingsTabId);
        }
      }}
      class={css({
        width: "100%",
        height: "100%",
        bg: "#161922",
        color: "fg.primary",
        display: "flex",
        overflow: "hidden",
        userSelect: "none",
      })}
    >
      {/* Calm macOS sidebar */}
      <aside
        class={css({
          width: "180px",
          flexShrink: 0,
          bg: "#11141B",
          padding: "20px 12px 14px",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
        })}
      >
        <div
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "18px",
          })}
        >
          <div
            class={css({
              padding: "0 10px",
              display: "flex",
              alignItems: "center",
              gap: "8px",
            })}
          >
            <span
              class={css({
                fontSize: "15px",
                fontWeight: "700",
                letterSpacing: "-0.02em",
                color: "fg.primary",
              })}
            >
              Koe
            </span>
          </div>

          <TabsList
            class={css({
              display: "flex",
              flexDirection: "column",
              gap: "2px",
            })}
          >
            <For each={navItems}>
              {(item) => {
                const selected = () => activeTab() === item.id;
                return (
                  <TabsTab
                    value={item.id}
                    class={css({
                      width: "100%",
                      padding: "8px 10px",
                      borderRadius: "8px",
                      border: "none",
                      fontSize: "13px",
                      fontWeight: "500",
                      textAlign: "left",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      transition: "background-color 120ms ease, color 120ms ease",
                    })}
                    style={{
                      "background-color": selected()
                        ? "rgba(255, 255, 255, 0.09)"
                        : "transparent",
                      color: selected()
                        ? "var(--colors-fg-primary)"
                        : "var(--colors-fg-muted)",
                    }}
                  >
                    <span
                      class={css({
                        display: "flex",
                        alignItems: "center",
                        gap: "9px",
                      })}
                    >
                      <NavIcon id={item.id} />
                      <span>{item.label}</span>
                    </span>
                    <Show when={item.alert?.()}>
                      <span
                        aria-hidden="true"
                        class={css({
                          width: "6px",
                          height: "6px",
                          borderRadius: "pill",
                          bg: "accent.warn",
                        })}
                      />
                    </Show>
                  </TabsTab>
                );
              }}
            </For>
          </TabsList>
        </div>

        <Button
          onClick={() => void openConfigFile()}
          class={css({
            width: "100%",
            padding: "7px 10px",
            borderRadius: "8px",
            bg: "transparent",
            color: "fg.subtle",
            border: "none",
            fontSize: "11.5px",
            textAlign: "left",
            cursor: "pointer",
            transition: "background-color 120ms ease, color 120ms ease",
            _hover: {
              bg: "rgba(255, 255, 255, 0.05)",
              color: "fg.muted",
            },
          })}
        >
          config.json を開く
        </Button>
      </aside>

      {/* Main scrollable content canvas */}
      <main
        class={css({
          flex: 1,
          minWidth: 0,
          height: "100%",
          overflowY: "auto",
          padding: "26px 28px 56px",
          position: "relative",
        })}
      >
        {/* Solid opaque bottom-center toast — never overlaps top buttons */}
        <Show when={saveFeedback()}>
          <div
            role="status"
            class={css({
              position: "fixed",
              bottom: "18px",
              left: "calc(180px + (100% - 180px) / 2)",
              transform: "translateX(-50%)",
              padding: "8px 14px",
              borderRadius: "pill",
              bg: "#252B3B",
              color: "#F5F7FA",
              fontSize: "12px",
              fontWeight: "500",
              display: "inline-flex",
              alignItems: "center",
              gap: "8px",
              boxShadow: "0 10px 28px rgba(0, 0, 0, 0.48)",
              pointerEvents: "none",
              zIndex: 40,
            })}
          >
            <span
              aria-hidden="true"
              class={css({
                width: "6px",
                height: "6px",
                borderRadius: "pill",
                bg: "accent.success",
              })}
            />
            <span>{saveFeedback()}</span>
          </div>
        </Show>

        <Show when={errorBanner()}>
          <div
            class={css({
              marginBottom: "16px",
              padding: "10px 14px",
              borderRadius: "10px",
              bg: "accent.errorSoft",
              color: "accent.error",
              fontSize: "12px",
              lineHeight: "1.5",
            })}
          >
            {errorBanner()}
          </div>
        </Show>

        {/* TAB 1: General */}
        <TabsPanel value="general">
          <Show when={config()}>
            {(cfg) => (
              <div
                class={css({
                  display: "flex",
                  flexDirection: "column",
                  gap: "24px",
                })}
              >
                <h1
                  class={css({
                    fontSize: "18px",
                    fontWeight: "600",
                    letterSpacing: "-0.02em",
                    margin: 0,
                  })}
                >
                  一般
                </h1>

                <SectionGroup title="起動">
                  <SettingRow
                    title="アプリ起動時に設定ウィンドウを開く"
                    description="オフにするとメニューバー常駐のみで起動します"
                    right={
                      <ToggleSwitch
                        label="アプリ起動時に設定ウィンドウを開く"
                        checked={cfg().open_settings_on_startup}
                        onChange={(checked) =>
                          void persistConfig((prev) => ({
                            ...prev,
                            open_settings_on_startup: checked,
                          }))
                        }
                      />
                    }
                  />
                </SectionGroup>

                <SectionGroup
                  title="ショートカット"
                  caption="修飾キー単体（右 ⌥ / Fn など）も、キー組み合わせ（⌘ + Return / ⌥ + Space など）もそのまま押して登録できます。"
                >
                  <For
                    each={[
                      {
                        target: "push_to_talk" as ShortcutTarget,
                        title: "Push-to-Talk",
                        description: "押している間、音声入力・AI 編集指示を録音",
                        value: () => cfg().shortcut,
                        defaultValue: DEFAULT_PTT_SHORTCUT,
                      },
                      {
                        target: "confirm" as ShortcutTarget,
                        title: "編集結果を確定して貼り付け",
                        description: "AI 編集のプレビュー中に確定して挿入",
                        value: () => cfg().confirm_shortcut,
                        defaultValue: DEFAULT_CONFIRM_SHORTCUT,
                      },
                      {
                        target: "cancel" as ShortcutTarget,
                        title: "キャンセル / 閉じる",
                        description: "録音・整形・AI 編集・レビューを中止",
                        value: () => cfg().cancel_shortcut,
                        defaultValue: DEFAULT_CANCEL_SHORTCUT,
                      },
                    ]}
                  >
                    {(row, index) => {
                      const isCapturing = () => capturingTarget() === row.target;
                      const isCustom = () =>
                        !shortcutsEqual(row.value(), row.defaultValue);

                      return (
                        <>
                          <Show when={index() > 0}>
                            <RowDivider />
                          </Show>
                          <SettingRow
                            title={row.title}
                            description={row.description}
                            right={
                              <Show
                                when={!isCapturing()}
                                fallback={
                                  <>
                                    <span
                                      class={css({
                                        padding: "5px 10px",
                                        borderRadius: "7px",
                                        bg: "rgba(74, 116, 201, 0.22)",
                                        color: "#93B4F5",
                                        fontSize: "11.5px",
                                        fontWeight: "600",
                                        whiteSpace: "nowrap",
                                      })}
                                    >
                                      キーを押してください…
                                    </span>
                                    <Button
                                      onClick={() => void handleCancelCapture()}
                                      class={ghostButtonClass}
                                    >
                                      中止
                                    </Button>
                                  </>
                                }
                              >
                                <kbd
                                  class={css({
                                    padding: "5px 10px",
                                    borderRadius: "7px",
                                    bg: "rgba(255, 255, 255, 0.075)",
                                    color: "fg.primary",
                                    fontFamily: "mono",
                                    fontSize: "11.5px",
                                    fontWeight: "500",
                                    whiteSpace: "nowrap",
                                  })}
                                >
                                  {formatShortcut(row.value())}
                                </kbd>
                                <Button
                                  onClick={() =>
                                    void handleStartCapture(row.target)
                                  }
                                  class={tonalButtonClass}
                                >
                                  変更
                                </Button>
                                <Show when={isCustom()}>
                                  <Button
                                    onClick={() =>
                                      handleResetShortcut(row.target)
                                    }
                                    class={ghostButtonClass}
                                  >
                                    戻す
                                  </Button>
                                </Show>
                              </Show>
                            }
                          />
                        </>
                      );
                    }}
                  </For>
                </SectionGroup>

                <SectionGroup title="テキスト取得・貼り付け">
                  <SettingRow
                    title="選択テキスト取得のフォールバック"
                    description="ブラウザ等で直接取得できない場合、一時的に ⌘C を使用"
                    right={
                      <ToggleSwitch
                        label="選択テキスト取得のフォールバック"
                        checked={cfg().input.clipboard_fallback_for_selection}
                        onChange={(checked) =>
                          void persistConfig((prev) => ({
                            ...prev,
                            input: {
                              ...prev.input,
                              clipboard_fallback_for_selection: checked,
                            },
                          }))
                        }
                      />
                    }
                  />
                  <RowDivider />
                  <SettingRow
                    title="貼り付け後にクリップボードを復元"
                    description="挿入完了後、元のクリップボード内容を自動で戻します"
                    right={
                      <ToggleSwitch
                        label="貼り付け後にクリップボードを復元"
                        checked={cfg().input.restore_clipboard}
                        onChange={(checked) =>
                          void persistConfig((prev) => ({
                            ...prev,
                            input: {
                              ...prev.input,
                              restore_clipboard: checked,
                            },
                          }))
                        }
                      />
                    }
                  />
                </SectionGroup>
              </div>
            )}
          </Show>
        </TabsPanel>

        {/* TAB 2: Voice & AI */}
        <TabsPanel value="voice">
          <Show when={config()}>
            {(cfg) => {
              const selectedLang = () => cfg().asr.language ?? "auto";
              const budgetPresetValue = () => {
                const v = String(cfg().llm.reasoning_budget_tokens);
                return BUDGET_PRESETS.some((p) => p.value === v) ? v : null;
              };

              return (
                <div
                  class={css({
                    display: "flex",
                    flexDirection: "column",
                    gap: "24px",
                  })}
                >
                  <h1
                    class={css({
                      fontSize: "18px",
                      fontWeight: "600",
                      letterSpacing: "-0.02em",
                      margin: 0,
                    })}
                  >
                    音声・AI
                  </h1>

                  <SectionGroup title="音声認識">
                    <SettingRow
                      title="認識言語"
                      description="Cohere Transcribe 2 Nano が対応する全 14 言語および自動検出"
                      right={
                        <Select
                          value={selectedLang()}
                          items={ASR_LANGUAGE_OPTIONS}
                          onValueChange={(val) => {
                            if (!val) return;
                            const nextLang = val === "auto" ? null : val;
                            if (nextLang === (cfg().asr.language ?? null)) {
                              return;
                            }
                            void persistConfig((prev) => ({
                              ...prev,
                              asr: { ...prev.asr, language: nextLang },
                            }));
                          }}
                        >
                          <SelectTrigger
                            aria-label="認識言語"
                            class={css({
                              minWidth: "188px",
                              padding: "6px 10px 6px 12px",
                              borderRadius: "8px",
                              bg: "rgba(255, 255, 255, 0.08)",
                              color: "fg.primary",
                              border: "none",
                              fontSize: "12.5px",
                              fontWeight: "500",
                              cursor: "pointer",
                              display: "inline-flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                              gap: "8px",
                              transition: "background-color 120ms ease",
                              _hover: { bg: "rgba(255, 255, 255, 0.13)" },
                            })}
                          >
                            <SelectValue
                              class={css({
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              })}
                            />
                            <svg
                              width="13"
                              height="13"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              stroke-width="2"
                              stroke-linecap="round"
                              stroke-linejoin="round"
                              aria-hidden="true"
                              style={{ opacity: 0.65, "flex-shrink": "0" }}
                            >
                              <path d="m6 9 6 6 6-6" />
                            </svg>
                          </SelectTrigger>

                          <SelectContent
                            class={css({
                              minWidth: "220px",
                              maxHeight: "260px",
                              overflowY: "auto",
                              padding: "4px",
                              borderRadius: "10px",
                              bg: "#212634",
                              boxShadow: "0 14px 32px rgba(0, 0, 0, 0.52)",
                              zIndex: 60,
                              outline: "none",
                            })}
                          >
                            <SelectList
                              class={css({
                                display: "flex",
                                flexDirection: "column",
                                gap: "1px",
                              })}
                            >
                              <For each={ASR_LANGUAGE_OPTIONS}>
                                {(opt) => (
                                  <SelectItem
                                    value={opt.value}
                                    label={opt.label}
                                    class={css({
                                      padding: "7px 10px",
                                      borderRadius: "7px",
                                      fontSize: "12.5px",
                                      color: "fg.primary",
                                      cursor: "pointer",
                                      display: "flex",
                                      alignItems: "center",
                                      justifyContent: "space-between",
                                      gap: "10px",
                                      outline: "none",
                                      "&[data-highlighted]": {
                                        bg: "rgba(255, 255, 255, 0.09)",
                                      },
                                    })}
                                  >
                                    <SelectItemText />
                                    <SelectItemIndicator
                                      class={css({
                                        color: "#8BAEF4",
                                        fontSize: "12px",
                                        fontWeight: "700",
                                      })}
                                    >
                                      ✓
                                    </SelectItemIndicator>
                                  </SelectItem>
                                )}
                              </For>
                            </SelectList>
                          </SelectContent>
                        </Select>
                      }
                    />
                  </SectionGroup>

                  <SectionGroup title="AI 整形・Reasoning">
                    <SettingRow
                      title="音声入力後に AI で自動整形"
                      description="誤変換の修復と自然な句読点調整を行います"
                      right={
                        <ToggleSwitch
                          label="音声入力後に AI で自動整形"
                          checked={cfg().llm.polish_dictation}
                          onChange={(checked) =>
                            void persistConfig((prev) => ({
                              ...prev,
                              llm: { ...prev.llm, polish_dictation: checked },
                            }))
                          }
                        />
                      }
                    />
                    <RowDivider />
                    <SettingRow
                      title="音声入力後の整形で Reasoning を使う"
                      description="オフにすると高速に整形します"
                      disabled={!cfg().llm.polish_dictation}
                      right={
                        <ToggleSwitch
                          label="音声入力後の整形で Reasoning を使う"
                          checked={cfg().llm.polish_reasoning}
                          disabled={!cfg().llm.polish_dictation}
                          onChange={(checked) =>
                            void persistConfig((prev) => ({
                              ...prev,
                              llm: { ...prev.llm, polish_reasoning: checked },
                            }))
                          }
                        />
                      }
                    />
                    <RowDivider />
                    <SettingRow
                      title="AI 編集で Reasoning を使う"
                      description="指示の追従精度を高めるため出力前に短く思考します"
                      right={
                        <ToggleSwitch
                          label="AI 編集で Reasoning を使う"
                          checked={cfg().llm.edit_reasoning}
                          onChange={(checked) =>
                            void persistConfig((prev) => ({
                              ...prev,
                              llm: { ...prev.llm, edit_reasoning: checked },
                            }))
                          }
                        />
                      }
                    />
                    <RowDivider />
                    <SettingRow
                      title="思考トークン上限"
                      description="長考しすぎないよう思考を自動で切り上げます"
                      right={
                        <div
                          class={css({
                            display: "flex",
                            alignItems: "center",
                            gap: "8px",
                          })}
                        >
                          <SegmentedControl
                            value={budgetPresetValue()}
                            onValueChange={(val) => {
                              if (val === null) return;
                              const num = Number.parseInt(val, 10);
                              if (
                                !Number.isNaN(num) &&
                                num !== cfg().llm.reasoning_budget_tokens
                              ) {
                                void persistConfig((prev) => ({
                                  ...prev,
                                  llm: {
                                    ...prev.llm,
                                    reasoning_budget_tokens: num,
                                  },
                                }));
                              }
                            }}
                            class={css({
                              display: "inline-flex",
                              padding: "2px",
                              borderRadius: "8px",
                              bg: "rgba(0, 0, 0, 0.26)",
                              gap: "2px",
                            })}
                          >
                            <For each={BUDGET_PRESETS}>
                              {(p) => (
                                <SegmentedControlItem
                                  value={p.value}
                                  class={css({
                                    padding: "4px 8px",
                                    borderRadius: "6px",
                                    border: "none",
                                    bg: "transparent",
                                    color: "fg.subtle",
                                    fontSize: "11px",
                                    fontWeight: "500",
                                    cursor: "pointer",
                                    transition:
                                      "background-color 120ms ease, color 120ms ease",
                                    "&[data-checked]": {
                                      bg: "rgba(255, 255, 255, 0.13)",
                                      color: "fg.primary",
                                    },
                                  })}
                                >
                                  {p.label}
                                </SegmentedControlItem>
                              )}
                            </For>
                          </SegmentedControl>

                          <NumberInput
                            value={cfg().llm.reasoning_budget_tokens}
                            min={0}
                            max={4096}
                            step={32}
                            onValueCommit={(val) => {
                              if (val === null) return;
                              const rounded = Math.round(val);
                              if (
                                rounded !== cfg().llm.reasoning_budget_tokens
                              ) {
                                void persistConfig((prev) => ({
                                  ...prev,
                                  llm: {
                                    ...prev.llm,
                                    reasoning_budget_tokens: rounded,
                                  },
                                }));
                              }
                            }}
                          >
                            <NumberInputGroup
                              class={css({
                                display: "inline-flex",
                                alignItems: "center",
                                borderRadius: "8px",
                                bg: "rgba(0, 0, 0, 0.26)",
                                overflow: "hidden",
                              })}
                            >
                              <NumberInputDecrement
                                aria-label="減らす"
                                class={numberStepperBtnClass}
                              >
                                −
                              </NumberInputDecrement>
                              <NumberInputControl
                                aria-label="思考トークン上限"
                                class={css({
                                  width: "48px",
                                  padding: "4px 2px",
                                  bg: "transparent",
                                  border: "none",
                                  color: "fg.primary",
                                  fontSize: "11.5px",
                                  fontFamily: "mono",
                                  textAlign: "center",
                                  userSelect: "text",
                                  outline: "none",
                                })}
                              />
                              <NumberInputIncrement
                                aria-label="増やす"
                                class={numberStepperBtnClass}
                              >
                                +
                              </NumberInputIncrement>
                            </NumberInputGroup>
                          </NumberInput>
                        </div>
                      }
                    />
                    <RowDivider />
                    <SettingRow
                      title="Temperature"
                      description="低いほど安定し、高いほど表現の幅が広がります（0.0〜2.0）"
                      right={
                        <NumberInput
                          value={cfg().llm.temperature}
                          min={0}
                          max={2}
                          step={0.05}
                          onValueCommit={(val) => {
                            if (val === null) return;
                            const rounded = Math.round(val * 100) / 100;
                            if (rounded !== cfg().llm.temperature) {
                              void persistConfig((prev) => ({
                                ...prev,
                                llm: { ...prev.llm, temperature: rounded },
                              }));
                            }
                          }}
                        >
                          <NumberInputGroup
                            class={css({
                              display: "inline-flex",
                              alignItems: "center",
                              borderRadius: "8px",
                              bg: "rgba(0, 0, 0, 0.26)",
                              overflow: "hidden",
                            })}
                          >
                            <NumberInputDecrement
                              aria-label="減らす"
                              class={numberStepperBtnClass}
                            >
                              −
                            </NumberInputDecrement>
                            <NumberInputControl
                              aria-label="Temperature"
                              class={css({
                                width: "48px",
                                padding: "4px 2px",
                                bg: "transparent",
                                border: "none",
                                color: "fg.primary",
                                fontSize: "11.5px",
                                fontFamily: "mono",
                                textAlign: "center",
                                userSelect: "text",
                                outline: "none",
                              })}
                            />
                            <NumberInputIncrement
                              aria-label="増やす"
                              class={numberStepperBtnClass}
                            >
                              +
                            </NumberInputIncrement>
                          </NumberInputGroup>
                        </NumberInput>
                      }
                    />
                  </SectionGroup>

                  <SectionGroup
                    title="システムプロンプト"
                    action={
                      <Show when={promptsDirty()}>
                        <Button
                          onClick={handleSavePrompts}
                          class={primaryButtonClass}
                        >
                          保存
                        </Button>
                      </Show>
                    }
                  >
                    <div
                      class={css({
                        padding: "12px 16px",
                        display: "flex",
                        flexDirection: "column",
                        gap: "8px",
                      })}
                    >
                      <div
                        class={css({
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                        })}
                      >
                        <span
                          class={css({
                            fontSize: "12.5px",
                            fontWeight: "500",
                            color: "fg.primary",
                          })}
                        >
                          AI 編集用
                        </span>
                        <Button
                          onClick={() => void handleResetPrompt("edit")}
                          class={ghostButtonClass}
                        >
                          デフォルトに戻す
                        </Button>
                      </div>
                      <Textarea
                        rows={4}
                        value={editPromptDraft()}
                        onValueChange={(val) => setEditPromptDraft(val)}
                        class={css({
                          width: "100%",
                          padding: "10px 12px",
                          borderRadius: "9px",
                          bg: "rgba(0, 0, 0, 0.24)",
                          border: "none",
                          color: "fg.primary",
                          fontSize: "11.5px",
                          lineHeight: "1.55",
                          fontFamily: "mono",
                          resize: "vertical",
                          userSelect: "text",
                          outline: "none",
                        })}
                      />
                    </div>

                    <RowDivider />

                    <div
                      class={css({
                        padding: "12px 16px",
                        display: "flex",
                        flexDirection: "column",
                        gap: "8px",
                      })}
                    >
                      <div
                        class={css({
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                        })}
                      >
                        <span
                          class={css({
                            fontSize: "12.5px",
                            fontWeight: "500",
                            color: "fg.primary",
                          })}
                        >
                          音声入力後整形用
                        </span>
                        <Button
                          onClick={() => void handleResetPrompt("polish")}
                          class={ghostButtonClass}
                        >
                          デフォルトに戻す
                        </Button>
                      </div>
                      <Textarea
                        rows={4}
                        value={polishPromptDraft()}
                        onValueChange={(val) => setPolishPromptDraft(val)}
                        class={css({
                          width: "100%",
                          padding: "10px 12px",
                          borderRadius: "9px",
                          bg: "rgba(0, 0, 0, 0.24)",
                          border: "none",
                          color: "fg.primary",
                          fontSize: "11.5px",
                          lineHeight: "1.55",
                          fontFamily: "mono",
                          resize: "vertical",
                          userSelect: "text",
                          outline: "none",
                        })}
                      />
                    </div>
                  </SectionGroup>
                </div>
              );
            }}
          </Show>
        </TabsPanel>

        {/* TAB 3: Models (unified download + runtime status, never auto-closes) */}
        <TabsPanel value="models">
          <div
            class={css({
              display: "flex",
              flexDirection: "column",
              gap: "24px",
            })}
          >
            <div
              class={css({
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "12px",
              })}
            >
              <div
                class={css({
                  display: "flex",
                  flexDirection: "column",
                  gap: "4px",
                })}
              >
                <div
                  class={css({
                    display: "flex",
                    alignItems: "center",
                    gap: "8px",
                  })}
                >
                  <h1
                    class={css({
                      fontSize: "18px",
                      fontWeight: "600",
                      letterSpacing: "-0.02em",
                      margin: 0,
                    })}
                  >
                    モデル
                  </h1>
                  <Show when={modelsReady()}>
                    <span
                      class={css({
                        padding: "2px 8px",
                        borderRadius: "pill",
                        bg: "rgba(52, 211, 153, 0.12)",
                        color: "#6EE7B7",
                        fontSize: "11px",
                        fontWeight: "600",
                      })}
                    >
                      準備完了
                    </span>
                  </Show>
                </div>
                <p
                  class={css({
                    fontSize: "12px",
                    color: "fg.muted",
                    margin: 0,
                  })}
                >
                  {setup().phase === "downloading"
                    ? "公式リポジトリから取得しています。中断しても次回から途中再開できます。"
                    : setup().phase === "loading"
                      ? "ダウンロードが完了しました。初回ロードを行っています…"
                      : modelsReady()
                        ? "すべての公式モデルがローカルに揃っています。完全オフラインで動作します。"
                        : "初回のみ公式モデルをローカルに保存します。取得後はオフラインで動作します。"}
                </p>
              </div>

              <Show when={!modelsReady()}>
                <Button
                  disabled={isDownloading()}
                  onClick={() => void handleDownload()}
                  class={primaryButtonClass}
                >
                  {setup().phase === "downloading"
                    ? "ダウンロード中…"
                    : setup().phase === "loading"
                      ? "読み込み中…"
                      : setup().phase === "error"
                        ? "再開"
                        : `ダウンロード (${formatBytes(remainingBytes())})`}
                </Button>
              </Show>
            </div>

            <Show when={setup().errorMessage}>
              <div
                class={css({
                  padding: "10px 14px",
                  borderRadius: "10px",
                  bg: "accent.errorSoft",
                  color: "accent.error",
                  fontSize: "12px",
                  lineHeight: "1.5",
                  wordBreak: "break-word",
                })}
              >
                {setup().errorMessage}
              </div>
            </Show>

            <SectionGroup title="組み込みモデル">
              <For each={setup().models}>
                {(item, index) => {
                  const pct = () =>
                    item.totalBytes > 0
                      ? Math.min(
                          100,
                          Math.round(
                            (item.downloadedBytes / item.totalBytes) * 100,
                          ),
                        )
                      : 0;
                  const runtimeDetail = () =>
                    item.id === "asr"
                      ? status()?.asr.detail
                      : status()?.llm.detail;

                  return (
                    <>
                      <Show when={index() > 0}>
                        <RowDivider />
                      </Show>
                      <div
                        class={css({
                          padding: "14px 16px",
                          display: "flex",
                          flexDirection: "column",
                          gap: "7px",
                        })}
                      >
                        <div
                          class={css({
                            display: "flex",
                            alignItems: "baseline",
                            justifyContent: "space-between",
                            gap: "12px",
                          })}
                        >
                          <div
                            class={css({
                              display: "flex",
                              alignItems: "baseline",
                              gap: "8px",
                              minWidth: 0,
                            })}
                          >
                            <span
                              class={css({
                                fontSize: "13px",
                                fontWeight: "600",
                                color: "fg.primary",
                                whiteSpace: "nowrap",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                              })}
                            >
                              {item.name}
                            </span>
                            <span
                              class={css({
                                fontSize: "11px",
                                color: "fg.subtle",
                                flexShrink: 0,
                              })}
                            >
                              {item.role}
                            </span>
                          </div>

                          <span
                            class={css({
                              fontSize: "11px",
                              fontFamily: "mono",
                              fontVariantNumeric: "tabular-nums",
                              flexShrink: 0,
                            })}
                            style={{
                              color:
                                item.status === "ready"
                                  ? "#6EE7B7"
                                  : item.status === "error"
                                    ? "#FCA5A5"
                                    : "var(--colors-fg-muted)",
                            }}
                          >
                            {modelStatusLabel(item)}
                          </span>
                        </div>

                        <div
                          class={css({
                            fontFamily: "mono",
                            fontSize: "11px",
                            color: "fg.subtle",
                            whiteSpace: "nowrap",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                          })}
                        >
                          {item.repo}
                        </div>

                        <Show
                          when={
                            item.status === "downloading" ||
                            item.status === "verifying" ||
                            (item.status !== "ready" && item.downloadedBytes > 0)
                          }
                        >
                          <Progress value={pct()} max={100}>
                            <ProgressTrack
                              class={css({
                                width: "100%",
                                height: "4px",
                                borderRadius: "pill",
                                bg: "rgba(255, 255, 255, 0.08)",
                                overflow: "hidden",
                              })}
                            >
                              <ProgressIndicator
                                class={css({
                                  height: "100%",
                                  borderRadius: "pill",
                                  transition: "width 160ms linear",
                                })}
                                style={{
                                  width: `${pct()}%`,
                                  "background-color":
                                    item.status === "error"
                                      ? "var(--colors-accent-error)"
                                      : "#4A74C9",
                                }}
                              />
                            </ProgressTrack>
                          </Progress>
                        </Show>

                        <Show when={item.status === "ready" && runtimeDetail()}>
                          <span
                            class={css({
                              fontSize: "11px",
                              color: "fg.subtle",
                            })}
                          >
                            {runtimeDetail()}
                          </span>
                        </Show>
                      </div>
                    </>
                  );
                }}
              </For>
            </SectionGroup>

            <SectionGroup title="保存先">
              <div
                class={css({
                  padding: "12px 16px",
                  fontFamily: "mono",
                  fontSize: "11.5px",
                  color: "fg.muted",
                  wordBreak: "break-all",
                  userSelect: "text",
                })}
              >
                {setup().modelsDir}
              </div>
            </SectionGroup>
          </div>
        </TabsPanel>

        {/* TAB 4: Permissions */}
        <TabsPanel value="permissions">
          <div
            class={css({
              display: "flex",
              flexDirection: "column",
              gap: "24px",
            })}
          >
            <div
              class={css({
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "12px",
              })}
            >
              <div
                class={css({
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                })}
              >
                <h1
                  class={css({
                    fontSize: "18px",
                    fontWeight: "600",
                    letterSpacing: "-0.02em",
                    margin: 0,
                  })}
                >
                  権限
                </h1>
                <Show when={!permissionsMissing()}>
                  <span
                    class={css({
                      padding: "2px 9px",
                      borderRadius: "pill",
                      bg: "rgba(52, 211, 153, 0.12)",
                      color: "#6EE7B7",
                      fontSize: "11px",
                      fontWeight: "600",
                    })}
                  >
                    すべて許可済み
                  </span>
                </Show>
              </div>
              <Button
                onClick={() => void handleRefreshPermissions()}
                class={tonalButtonClass}
              >
                再確認
              </Button>
            </div>

            <SectionGroup
              title="macOS プライバシー設定"
              caption="システム設定で権限をオンにした直後は、macOS の仕様により Koe の再起動が必要になる場合があります。"
            >
              <SettingRow
                title="アクセシビリティ"
                description="選択中テキストの読み取りと、結果の自動貼り付けに使用"
                right={
                  <>
                    <PermissionBadge granted={permissions().accessibility} />
                    <Button
                      onClick={() =>
                        void openMacosPermissionSettings("accessibility")
                      }
                      class={tonalButtonClass}
                    >
                      設定を開く
                    </Button>
                  </>
                }
              />
              <RowDivider />
              <SettingRow
                title="入力監視"
                description="グローバルショートカット検知と、HUD 表示中のキー捕捉に使用"
                right={
                  <>
                    <PermissionBadge granted={permissions().input_monitoring} />
                    <Button
                      onClick={() =>
                        void openMacosPermissionSettings("input_monitoring")
                      }
                      class={tonalButtonClass}
                    >
                      設定を開く
                    </Button>
                  </>
                }
              />
              <RowDivider />
              <SettingRow
                title="マイク"
                description="音声入力の録音に使用"
                right={
                  <>
                    <PermissionBadge granted={permissions().microphone} />
                    <Button
                      onClick={() =>
                        void openMacosPermissionSettings("microphone")
                      }
                      class={tonalButtonClass}
                    >
                      設定を開く
                    </Button>
                  </>
                }
              />
            </SectionGroup>
          </div>
        </TabsPanel>
      </main>
    </Tabs>
  );
}
