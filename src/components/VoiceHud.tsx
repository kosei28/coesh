import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import { Separator } from "@ui-sdk/solid/separator";
import { createEffect, createMemo, Match, Show, Switch } from "solid-js";
import { css } from "../../styled-system/css";
import type { HudState } from "../types/hud.ts";
import { WaveformMeter } from "./WaveformMeter.tsx";

interface VoiceHudProps {
  state: HudState;
}

export function VoiceHud(props: VoiceHudProps) {
  let transcriptEl: HTMLDivElement | undefined;

  const isEdit = createMemo(() => props.state.mode === "edit");
  const isBusy = createMemo(
    () => props.state.phase === "editing" || props.state.phase === "polishing",
  );

  // Auto-scroll transcript container to the latest text on long dictations / LLM streams
  createEffect(
    () => [
      props.state.visible,
      props.state.committedText,
      props.state.provisionalText,
      props.state.llmOutput,
    ],
    () => {
      if (transcriptEl) {
        transcriptEl.scrollTop = transcriptEl.scrollHeight;
      }
    },
  );

  const phaseLabel = createMemo(() => {
    switch (props.state.phase) {
      case "listening":
        return isEdit() ? "編集指示を聴き取り中..." : "聴き取り中...";
      case "polishing":
        return `${props.state.llmModelLabel} で句読点・変換を調整中...`;
      case "editing":
        return `${props.state.llmModelLabel} で編集中...`;
      case "reviewing":
        return "編集完了 — Enter で確定 / Esc で取消";
      case "done":
        return isEdit() ? "選択テキストを置換しました" : "入力欄に挿入しました";
      case "error":
        return "エラー";
      default:
        return "待機中";
    }
  });

  const dotColor = createMemo(() => {
    switch (props.state.phase) {
      case "error":
        return "var(--colors-accent-error)";
      case "reviewing":
      case "done":
        return "var(--colors-accent-success)";
      default:
        return isEdit()
          ? "var(--colors-accent-edit)"
          : "var(--colors-accent-dictate)";
    }
  });

  const truncatedSelection = createMemo(() => {
    const raw = props.state.selectedText?.replace(/\s+/g, " ").trim() ?? "";
    if (raw.length <= 68) return raw;
    return `${raw.slice(0, 68)}…`;
  });

  return (
    <Show when={props.state.visible}>
      <div
        role="status"
        aria-live="polite"
        class={css({
          width: "100%",
          height: "100%",
          padding: "10px",
          display: "flex",
          alignItems: "flex-end",
          justifyContent: "center",
        })}
      >
        <section
          class={css({
            width: "100%",
            maxWidth: "520px",
            borderRadius: "hud",
            bg: "surface.hud",
            borderWidth: "1px",
            borderStyle: "solid",
            borderColor: "surface.hudBorder",
            backdropFilter: "blur(24px) saturate(180%)",
            boxShadow:
              "0 18px 42px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
            padding: "12px 15px 10px",
            display: "flex",
            flexDirection: "column",
            gap: "8px",
            animation: "hudEnter 150ms cubic-bezier(0.16, 1, 0.3, 1)",
          })}
        >
          {/* Header Row */}
          <header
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
                gap: "8px",
                minWidth: 0,
              })}
            >
              <span
                aria-hidden="true"
                class={css({
                  width: "8px",
                  height: "8px",
                  borderRadius: "pill",
                  flexShrink: 0,
                })}
                style={{
                  "background-color": dotColor(),
                  animation:
                    props.state.phase === "listening" || isBusy()
                      ? "pulseDot 1.2s ease-in-out infinite"
                      : "none",
                }}
              />
              <span
                class={css({
                  fontSize: "10px",
                  fontWeight: "700",
                  letterSpacing: "0.06em",
                  textTransform: "uppercase",
                  padding: "2px 7px",
                  borderRadius: "pill",
                  borderWidth: "1px",
                  borderStyle: "solid",
                  flexShrink: 0,
                })}
                style={{
                  "background-color": isEdit()
                    ? "var(--colors-accent-edit-soft)"
                    : "var(--colors-accent-dictate-soft)",
                  "border-color": isEdit()
                    ? "var(--colors-accent-edit-border)"
                    : "var(--colors-accent-dictate-border)",
                  color: isEdit()
                    ? "var(--colors-accent-edit)"
                    : "var(--colors-accent-dictate)",
                }}
              >
                {isEdit() ? "AI Edit" : "Dictate"}
              </span>
              <span
                class={css({
                  fontSize: "12px",
                  fontWeight: "500",
                  color: "fg.muted",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                })}
              >
                {phaseLabel()}
              </span>
            </div>

            <Switch>
              <Match when={props.state.phase === "listening"}>
                <WaveformMeter
                  level={props.state.audioLevel}
                  mode={props.state.mode}
                  active={true}
                />
              </Match>
              <Match when={isBusy()}>
                <Progress
                  aria-label={phaseLabel()}
                  class={css({
                    width: "84px",
                    display: "flex",
                    alignItems: "center",
                  })}
                >
                  <ProgressTrack
                    class={css({
                      width: "100%",
                      height: "4px",
                      borderRadius: "pill",
                      bg: "surface.inset",
                      overflow: "hidden",
                      position: "relative",
                    })}
                  >
                    <ProgressIndicator
                      class={css({
                        width: "45%",
                        height: "100%",
                        borderRadius: "pill",
                        animation: "shimmerText 0.9s ease-in-out infinite",
                      })}
                      style={{
                        "background-color": isEdit()
                          ? "var(--colors-accent-edit)"
                          : "var(--colors-accent-dictate)",
                      }}
                    />
                  </ProgressTrack>
                </Progress>
              </Match>
            </Switch>
          </header>

          {/* Selected Text Preview (AI Edit mode) */}
          <Show when={isEdit() && truncatedSelection().length > 0}>
            <div
              class={css({
                display: "flex",
                alignItems: "center",
                gap: "6px",
                padding: "4px 8px",
                borderRadius: "8px",
                bg: "surface.inset",
                borderWidth: "1px",
                borderStyle: "solid",
                borderColor: "surface.insetBorder",
                fontSize: "11px",
                color: "fg.muted",
              })}
            >
              <span
                class={css({
                  fontWeight: "600",
                  color: "accent.edit",
                  flexShrink: 0,
                })}
              >
                選択中:
              </span>
              <span
                class={css({
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                })}
              >
                {truncatedSelection()}
              </span>
            </div>
          </Show>

          {/* Main Live Transcript / LLM Streaming Output / Error */}
          <div
            ref={transcriptEl}
            class={css({
              minHeight: "42px",
              maxHeight: "96px",
              overflowY: "auto",
              fontSize: "14px",
              lineHeight: "1.55",
              color: "fg.primary",
              wordBreak: "break-word",
            })}
          >
            <Switch>
              <Match when={props.state.phase === "error"}>
                <div
                  class={css({
                    padding: "6px 9px",
                    borderRadius: "8px",
                    bg: "accent.errorSoft",
                    color: "accent.error",
                    fontSize: "12px",
                    lineHeight: "1.45",
                  })}
                >
                  {props.state.errorMessage ?? "不明なエラーが発生しました"}
                </div>
              </Match>

              <Match
                when={
                  props.state.phase === "polishing" &&
                  props.state.llmOutput.length > 0
                }
              >
                <span>{props.state.llmOutput}</span>
              </Match>

              <Match
                when={
                  isEdit() &&
                  (props.state.phase === "editing" ||
                    props.state.phase === "reviewing" ||
                    props.state.phase === "done") &&
                  props.state.llmOutput.length > 0
                }
              >
                <div>
                  <Show when={props.state.committedText.length > 0}>
                    <div
                      class={css({
                        fontSize: "11px",
                        color: "fg.subtle",
                        marginBottom: "3px",
                      })}
                    >
                      指示: {props.state.committedText}
                    </div>
                  </Show>
                  <span>{props.state.llmOutput}</span>
                </div>
              </Match>

              <Match
                when={
                  props.state.committedText.length > 0 ||
                  props.state.provisionalText.length > 0
                }
              >
                <span>{props.state.committedText}</span>
                <Show when={props.state.provisionalText.length > 0}>
                  <span
                    class={css({
                      color: "rgba(245, 247, 250, 0.86)",
                    })}
                  >
                    {props.state.provisionalText}
                  </span>
                </Show>
              </Match>

              <Match when={true}>
                <span class={css({ color: "fg.subtle", fontSize: "13px" })}>
                  {isEdit()
                    ? "編集指示を話してください（例: もっと丁寧に言い換えて / 英語に翻訳して）"
                    : "話すと自然な区切りでリアルタイムに表示されます…"}
                </span>
              </Match>
            </Switch>
          </div>

          <Separator
            class={css({
              height: "1px",
              width: "100%",
              bg: "surface.insetBorder",
              border: "none",
              margin: 0,
            })}
          />

          {/* Subtle Footer Metadata */}
          <footer
            class={css({
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              fontSize: "10.5px",
              color: "fg.subtle",
              gap: "8px",
            })}
          >
            <Show
              when={props.state.phase === "reviewing"}
              fallback={
                <Show
                  when={props.state.phase === "editing"}
                  fallback={
                    <span>
                      <kbd
                        class={css({
                          fontFamily: "mono",
                          fontSize: "10px",
                          padding: "1px 5px",
                          borderRadius: "5px",
                          bg: "surface.inset",
                          borderWidth: "1px",
                          borderStyle: "solid",
                          borderColor: "surface.insetBorder",
                          color: "fg.muted",
                        })}
                      >
                        {props.state.shortcutLabel}
                      </kbd>{" "}
                      を離すと確定
                    </span>
                  }
                >
                  <span
                    class={css({
                      display: "inline-flex",
                      alignItems: "center",
                      gap: "6px",
                      flexWrap: "wrap",
                    })}
                  >
                    <span>
                      <kbd
                        class={css({
                          fontFamily: "mono",
                          fontSize: "10px",
                          padding: "1px 5px",
                          borderRadius: "5px",
                          bg: "surface.inset",
                          borderWidth: "1px",
                          borderStyle: "solid",
                          borderColor: "surface.insetBorder",
                          color: "fg.muted",
                        })}
                      >
                        Esc
                      </kbd>{" "}
                      キャンセル
                    </span>
                    <span>
                      <kbd
                        class={css({
                          fontFamily: "mono",
                          fontSize: "10px",
                          padding: "1px 5px",
                          borderRadius: "5px",
                          bg: "surface.inset",
                          borderWidth: "1px",
                          borderStyle: "solid",
                          borderColor: "surface.insetBorder",
                          color: "accent.edit",
                        })}
                      >
                        {props.state.shortcutLabel}
                      </kbd>{" "}
                      割り込み指示
                    </span>
                  </span>
                </Show>
              }
            >
              <span
                class={css({
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "6px",
                  flexWrap: "wrap",
                })}
              >
                <span>
                  <kbd
                    class={css({
                      fontFamily: "mono",
                      fontSize: "10px",
                      padding: "1px 5px",
                      borderRadius: "5px",
                      bg: "surface.inset",
                      borderWidth: "1px",
                      borderStyle: "solid",
                      borderColor: "surface.insetBorder",
                      color: "accent.success",
                    })}
                  >
                    Enter
                  </kbd>{" "}
                  確定
                </span>
                <span>
                  <kbd
                    class={css({
                      fontFamily: "mono",
                      fontSize: "10px",
                      padding: "1px 5px",
                      borderRadius: "5px",
                      bg: "surface.inset",
                      borderWidth: "1px",
                      borderStyle: "solid",
                      borderColor: "surface.insetBorder",
                      color: "fg.muted",
                    })}
                  >
                    Esc
                  </kbd>{" "}
                  取消
                </span>
                <span>
                  <kbd
                    class={css({
                      fontFamily: "mono",
                      fontSize: "10px",
                      padding: "1px 5px",
                      borderRadius: "5px",
                      bg: "surface.inset",
                      borderWidth: "1px",
                      borderStyle: "solid",
                      borderColor: "surface.insetBorder",
                      color: "accent.edit",
                    })}
                  >
                    {props.state.shortcutLabel}
                  </kbd>{" "}
                  追加編集
                </span>
              </span>
            </Show>

            <div
              class={css({
                display: "flex",
                alignItems: "center",
                gap: "8px",
                fontFamily: "mono",
                fontSize: "10px",
              })}
            >
              <span
                class={css({
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "4px",
                })}
              >
                <span
                  aria-hidden="true"
                  class={css({
                    width: "5px",
                    height: "5px",
                    borderRadius: "pill",
                  })}
                  style={{
                    "background-color": props.state.asrReady
                      ? "var(--colors-accent-success)"
                      : "var(--colors-accent-warn)",
                  }}
                />
                {props.state.asrModelLabel}
              </span>

              <Show when={isEdit()}>
                <span
                  class={css({
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "4px",
                  })}
                >
                  <span
                    aria-hidden="true"
                    class={css({
                      width: "5px",
                      height: "5px",
                      borderRadius: "pill",
                    })}
                    style={{
                      "background-color": props.state.llmReady
                        ? "var(--colors-accent-success)"
                        : "var(--colors-accent-warn)",
                    }}
                  />
                  {props.state.llmModelLabel}
                </span>
              </Show>
            </div>
          </footer>
        </section>
      </div>
    </Show>
  );
}
