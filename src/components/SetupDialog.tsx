import { Button } from "@ui-sdk/solid/button";
import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import { Separator } from "@ui-sdk/solid/separator";
import { createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { css } from "../../styled-system/css";
import {
  dismissSetup,
  fetchSetupState,
  startModelDownload,
  subscribeSetupState,
} from "../lib/tauri.ts";
import {
  INITIAL_SETUP_STATE,
  type ModelDownloadItem,
  type SetupState,
} from "../types/hud.ts";

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
  }
  return `${Math.round(bytes / 1024)} KB`;
}

function statusLabel(item: ModelDownloadItem): string {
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

export function SetupDialog() {
  const [setup, setSetup] = createSignal<SetupState>(INITIAL_SETUP_STATE);

  onSettled(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    void fetchSetupState().then((st) => {
      if (active) setSetup(st);
    });

    void subscribeSetupState((next) => {
      if (active) setSetup(next);
    }).then((fn) => {
      if (active) unlisten = fn;
      else fn();
    });

    return () => {
      active = false;
      unlisten?.();
    };
  });

  const isWorking = createMemo(
    () => setup().phase === "downloading" || setup().phase === "loading",
  );

  const isReady = createMemo(
    () => setup().phase === "ready" && !setup().needsDownload,
  );

  const remainingBytes = createMemo(() =>
    setup()
      .models.filter((m) => m.status !== "ready")
      .reduce((acc, m) => acc + Math.max(0, m.totalBytes - m.downloadedBytes), 0),
  );

  const headerCopy = createMemo(() => {
    switch (setup().phase) {
      case "downloading":
        return {
          title: "モデルをダウンロード中",
          subtitle:
            "公式リポジトリから取得しています。途中で閉じても次回から途中再開できます。",
        };
      case "loading":
        return {
          title: "モデルを初期化中",
          subtitle:
            "ダウンロードが完了しました。初回ロードを行っています…",
        };
      case "ready":
        return {
          title: "準備ができました",
          subtitle:
            "すべての公式モデルがローカルに揃いました。以降は完全オフラインで動作します。",
        };
      case "error":
        return {
          title: "ダウンロードが中断されました",
          subtitle:
            "取得済みのデータは保持されています。ネットワークを確認して再試行してください。",
        };
      default:
        return {
          title: "モデルのダウンロード",
          subtitle:
            "初回のみ以下の公式モデルをローカルに保存します。取得後はネットワーク不要で動作します。",
        };
    }
  });

  const handleDownload = async () => {
    const next = await startModelDownload();
    setSetup(next);
  };

  return (
    <main
      class={css({
        width: "100%",
        height: "100%",
        bg: "surface.panel",
        color: "fg.primary",
        padding: "24px 24px 20px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        gap: "16px",
        userSelect: "none",
      })}
    >
      <div
        class={css({
          display: "flex",
          flexDirection: "column",
          gap: "14px",
        })}
      >
        {/* Phase-aware header */}
        <header
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "5px",
          })}
        >
          <div
            class={css({
              display: "flex",
              alignItems: "center",
              gap: "8px",
            })}
          >
            <Show when={isReady()}>
              <span
                aria-hidden="true"
                class={css({
                  width: "8px",
                  height: "8px",
                  borderRadius: "pill",
                  bg: "accent.success",
                  flexShrink: 0,
                })}
              />
            </Show>
            <h1
              class={css({
                fontSize: "17px",
                fontWeight: "700",
                letterSpacing: "-0.015em",
                color: "fg.primary",
                margin: 0,
              })}
            >
              {headerCopy().title}
            </h1>
          </div>
          <p
            class={css({
              fontSize: "12.5px",
              lineHeight: "1.55",
              color: "fg.muted",
              margin: 0,
            })}
          >
            {headerCopy().subtitle}
          </p>
        </header>

        {/* Official model cards */}
        <div
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          })}
        >
          <For each={setup().models}>
            {(item) => {
              const pct = () =>
                item.totalBytes > 0
                  ? Math.min(
                      100,
                      Math.round((item.downloadedBytes / item.totalBytes) * 100),
                    )
                  : 0;

              return (
                <section
                  class={css({
                    padding: "12px 14px",
                    borderRadius: "card",
                    bg: "surface.inset",
                    borderWidth: "1px",
                    borderStyle: "solid",
                    borderColor: "surface.insetBorder",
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
                      gap: "10px",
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
                          fontSize: "13.5px",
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
                            ? "var(--colors-accent-success)"
                            : item.status === "error"
                              ? "var(--colors-accent-error)"
                              : "var(--colors-fg-muted)",
                      }}
                    >
                      {statusLabel(item)}
                    </span>
                  </div>

                  <div
                    class={css({
                      fontFamily: "mono",
                      fontSize: "10.5px",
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
                      item.status === "ready" ||
                      item.downloadedBytes > 0
                    }
                  >
                    <Progress
                      value={item.status === "verifying" ? undefined : pct()}
                      min={0}
                      max={100}
                      aria-label={`${item.name} の進捗`}
                    >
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
                            transition: "width 120ms linear",
                          })}
                          style={{
                            "background-color":
                              item.status === "ready"
                                ? "var(--colors-accent-success)"
                                : item.id === "asr"
                                  ? "var(--colors-accent-dictate)"
                                  : "var(--colors-accent-edit)",
                          }}
                        />
                      </ProgressTrack>
                    </Progress>
                  </Show>
                </section>
              );
            }}
          </For>
        </div>

        {/* Error banner */}
        <Show when={setup().errorMessage}>
          {(err) => (
            <div
              class={css({
                padding: "9px 11px",
                borderRadius: "9px",
                bg: "accent.errorSoft",
                color: "accent.error",
                fontSize: "11.5px",
                lineHeight: "1.5",
                wordBreak: "break-word",
              })}
            >
              {err()}
            </div>
          )}
        </Show>

        {/* Quick usage note shown only after completion (window stays open until user closes it) */}
        <Show when={isReady()}>
          <div
            class={css({
              padding: "10px 12px",
              borderRadius: "10px",
              bg: "accent.successSoft",
              borderWidth: "1px",
              borderStyle: "solid",
              borderColor: "rgba(52, 211, 153, 0.24)",
              fontSize: "12px",
              lineHeight: "1.6",
              color: "fg.primary",
              display: "flex",
              flexDirection: "column",
              gap: "2px",
            })}
          >
            <div>右 ⌥ Option 長押しで音声入力、テキスト選択中の長押しで AI 編集ができます。</div>
            <div class={css({ fontSize: "11px", color: "fg.muted" })}>
              設定やモデルの確認はメニューバーの Koe アイコンからいつでも開けます。
            </div>
          </div>
        </Show>
      </div>

      {/* Footer */}
      <div
        class={css({
          display: "flex",
          flexDirection: "column",
          gap: "12px",
        })}
      >
        <Separator
          class={css({
            height: "1px",
            width: "100%",
            bg: "surface.insetBorder",
            border: "none",
            margin: 0,
          })}
        />

        <div
          class={css({
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
          })}
        >
          <span
            class={css({
              fontSize: "11px",
              color: "fg.subtle",
              fontFamily: "mono",
              fontVariantNumeric: "tabular-nums",
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
            })}
          >
            {remainingBytes() > 0
              ? `残り 約 ${formatBytes(remainingBytes())}`
              : "Application Support/com.koe.app/models"}
          </span>

          <div
            class={css({
              display: "flex",
              alignItems: "center",
              gap: "8px",
              flexShrink: 0,
            })}
          >
            <Show
              when={!isReady()}
              fallback={
                <Button
                  onClick={() => void dismissSetup()}
                  class={css({
                    padding: "7px 16px",
                    borderRadius: "8px",
                    fontSize: "12.5px",
                    fontWeight: "600",
                    bg: "accent.success",
                    color: "#09100E",
                    border: "none",
                    cursor: "pointer",
                    _hover: { opacity: "0.92" },
                  })}
                >
                  使い始める
                </Button>
              }
            >
              <Button
                disabled={isWorking()}
                onClick={() => void dismissSetup()}
                class={css({
                  padding: "7px 12px",
                  borderRadius: "8px",
                  fontSize: "12.5px",
                  fontWeight: "500",
                  bg: "surface.inset",
                  borderWidth: "1px",
                  borderStyle: "solid",
                  borderColor: "surface.insetBorder",
                  color: "fg.muted",
                  cursor: "pointer",
                  _hover: { bg: "rgba(255, 255, 255, 0.1)" },
                  _disabled: { opacity: "0.4", cursor: "not-allowed" },
                })}
              >
                あとで
              </Button>

              <Button
                disabled={isWorking()}
                onClick={handleDownload}
                pendingAnnouncement="モデルをダウンロードしています"
                class={css({
                  padding: "7px 15px",
                  borderRadius: "8px",
                  fontSize: "12.5px",
                  fontWeight: "600",
                  bg: "accent.dictate",
                  color: "#081018",
                  border: "none",
                  cursor: "pointer",
                  _hover: { opacity: "0.92" },
                  _disabled: { opacity: "0.5", cursor: "not-allowed" },
                })}
              >
                {setup().phase === "error"
                  ? "再試行"
                  : setup().phase === "loading"
                    ? "初期化中…"
                    : setup().phase === "downloading"
                      ? "ダウンロード中…"
                      : "ダウンロードを開始"}
              </Button>
            </Show>
          </div>
        </div>
      </div>
    </main>
  );
}
