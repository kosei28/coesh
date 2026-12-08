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
      return "ダウンロード済み";
    case "downloading": {
      const pct =
        item.totalBytes > 0
          ? Math.min(100, Math.round((item.downloadedBytes / item.totalBytes) * 100))
          : 0;
      const speed =
        item.speedBps > 0 ? ` ・ ${(item.speedBps / (1024 * 1024)).toFixed(1)} MB/s` : "";
      return `${pct}% (${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)}${speed})`;
    }
    case "verifying":
      return "SHA-256 検証中...";
    case "error":
      return "エラー";
    default:
      return item.downloadedBytes > 0
        ? `一時停止中 (${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)})`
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

  const remainingBytes = createMemo(() =>
    setup()
      .models.filter((m) => m.status !== "ready")
      .reduce((acc, m) => acc + Math.max(0, m.totalBytes - m.downloadedBytes), 0),
  );

  const handleDownload = async () => {
    const next = await startModelDownload();
    setSetup(next);
  };

  return (
    <main
      class={css({
        width: "100%",
        height: "100%",
        bg: "#12151C",
        color: "fg.primary",
        padding: "22px 24px 20px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        gap: "14px",
        userSelect: "none",
      })}
    >
      <div
        class={css({
          display: "flex",
          flexDirection: "column",
          gap: "12px",
        })}
      >
        <header
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "4px",
          })}
        >
          <h1
            class={css({
              fontSize: "17px",
              fontWeight: "700",
              letterSpacing: "-0.01em",
              color: "fg.primary",
            })}
          >
            ローカルモデルのダウンロード確認
          </h1>
          <p
            class={css({
              fontSize: "12.5px",
              lineHeight: "1.55",
              color: "fg.muted",
            })}
          >
            Koe は組み込みのネイティブ Metal ランタイム（Candle / llama.cpp）で完全オフライン動作します。
            初回のみ以下の公式モデルをダウンロードしますか？
          </p>
        </header>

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
                    padding: "11px 13px",
                    borderRadius: "12px",
                    bg: "surface.inset",
                    borderWidth: "1px",
                    borderStyle: "solid",
                    borderColor: "surface.insetBorder",
                    display: "flex",
                    flexDirection: "column",
                    gap: "6px",
                  })}
                >
                  <div
                    class={css({
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "8px",
                    })}
                  >
                    <div
                      class={css({
                        display: "flex",
                        alignItems: "center",
                        gap: "7px",
                        minWidth: 0,
                      })}
                    >
                      <span
                        class={css({
                          fontSize: "10px",
                          fontWeight: "700",
                          padding: "1.5px 6px",
                          borderRadius: "pill",
                          borderWidth: "1px",
                          borderStyle: "solid",
                          flexShrink: 0,
                        })}
                        style={{
                          "background-color":
                            item.id === "asr"
                              ? "var(--colors-accent-dictate-soft)"
                              : "var(--colors-accent-edit-soft)",
                          "border-color":
                            item.id === "asr"
                              ? "var(--colors-accent-dictate-border)"
                              : "var(--colors-accent-edit-border)",
                          color:
                            item.id === "asr"
                              ? "var(--colors-accent-dictate)"
                              : "var(--colors-accent-edit)",
                        }}
                      >
                        {item.id.toUpperCase()}
                      </span>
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
                    </div>

                    <span
                      class={css({
                        fontSize: "11px",
                        fontFamily: "mono",
                        flexShrink: 0,
                      })}
                      style={{
                        color:
                          item.status === "ready"
                            ? "var(--colors-accent-success)"
                            : "var(--colors-fg-muted)",
                      }}
                    >
                      {statusLabel(item)}
                    </span>
                  </div>

                  <div
                    class={css({
                      fontSize: "11px",
                      color: "fg.subtle",
                      display: "flex",
                      justifyContent: "space-between",
                      gap: "8px",
                    })}
                  >
                    <span>{item.role}</span>
                    <span
                      class={css({
                        fontFamily: "mono",
                        fontSize: "10.5px",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      })}
                    >
                      {item.repo}
                    </span>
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
                      aria-label={`${item.name} download progress`}
                    >
                      <ProgressTrack
                        class={css({
                          width: "100%",
                          height: "5px",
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

        <Show when={setup().errorMessage}>
          {(err) => (
            <div
              class={css({
                padding: "8px 10px",
                borderRadius: "8px",
                bg: "accent.errorSoft",
                color: "accent.error",
                fontSize: "11.5px",
                lineHeight: "1.45",
                wordBreak: "break-word",
              })}
            >
              {err()}
            </div>
          )}
        </Show>

        <Show when={setup().phase === "loading"}>
          <div
            class={css({
              fontSize: "12px",
              color: "accent.dictate",
            })}
          >
            ダウンロード完了！組み込みランタイムを初期化しています...
          </div>
        </Show>

        <Show when={setup().phase === "ready" && !setup().needsDownload}>
          <div
            class={css({
              fontSize: "12px",
              color: "accent.success",
            })}
          >
            すべてのモデルの準備が完了しました。右 ⌥ Option 長押しで使えます。
          </div>
        </Show>
      </div>

      <div
        class={css({
          display: "flex",
          flexDirection: "column",
          gap: "10px",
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
            gap: "10px",
          })}
        >
          <span
            class={css({
              fontSize: "11px",
              color: "fg.subtle",
              fontFamily: "mono",
            })}
          >
            {remainingBytes() > 0
              ? `合計ダウンロード容量: 約 ${formatBytes(remainingBytes())}`
              : "保存先: Application Support/com.koe.app/models"}
          </span>

          <div
            class={css({
              display: "flex",
              alignItems: "center",
              gap: "8px",
            })}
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
                _disabled: { opacity: "0.45", cursor: "not-allowed" },
              })}
            >
              {setup().needsDownload ? "今はスキップ" : "閉じる"}
            </Button>

            <Show when={setup().needsDownload}>
              <Button
                disabled={isWorking()}
                onClick={handleDownload}
                pendingAnnouncement="モデルをダウンロードしています"
                class={css({
                  padding: "7px 14px",
                  borderRadius: "8px",
                  fontSize: "12.5px",
                  fontWeight: "600",
                  bg: "accent.dictate",
                  color: "#0A0D12",
                  border: "none",
                  cursor: "pointer",
                  _hover: { opacity: "0.92" },
                  _disabled: { opacity: "0.55", cursor: "not-allowed" },
                })}
              >
                {setup().phase === "error"
                  ? "再試行する"
                  : isWorking()
                    ? "ダウンロード中..."
                    : "ダウンロードして開始"}
              </Button>
            </Show>
          </div>
        </div>
      </div>
    </main>
  );
}
