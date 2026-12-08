import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import { createEffect, createMemo, Match, Show, Switch } from "solid-js";
import { css } from "../../styled-system/css";
import { resizeOverlay } from "../lib/tauri.ts";
import type { HudState } from "../types/hud.ts";
import { WaveformMeter } from "./WaveformMeter.tsx";

interface VoiceHudProps {
  state: HudState;
}

export function VoiceHud(props: VoiceHudProps) {
  let cardEl: HTMLElement | undefined;
  let transcriptEl: HTMLDivElement | undefined;

  const isEdit = createMemo(() => props.state.mode === "edit");
  const isBusy = createMemo(
    () => props.state.phase === "editing" || props.state.phase === "polishing",
  );

  // Sync the native NSWindow frame tightly to the card's exact rendered height so macOS
  // draws an unclipped native shadow outside the card where mouse events pass through.
  const syncWindowHeight = () => {
    if (!cardEl || !props.state.visible) return;
    const h = Math.ceil(cardEl.getBoundingClientRect().height);
    if (h > 0) {
      void resizeOverlay(h);
    }
  };

  createEffect(
    () => [
      props.state.visible,
      props.state.phase,
      props.state.mode,
      props.state.committedText,
      props.state.provisionalText,
      props.state.selectedText,
      props.state.llmOutput,
      props.state.errorMessage,
    ],
    () => {
      if (transcriptEl) {
        transcriptEl.scrollTop = transcriptEl.scrollHeight;
      }
      if (!props.state.visible || !cardEl) return;
      syncWindowHeight();
      const rafId = requestAnimationFrame(() => syncWindowHeight());
      const observer = new ResizeObserver(() => syncWindowHeight());
      observer.observe(cardEl);
      return () => {
        cancelAnimationFrame(rafId);
        observer.disconnect();
      };
    },
  );

  const phaseLabel = createMemo(() => {
    switch (props.state.phase) {
      case "listening":
        return isEdit() ? "編集指示" : "聴き取り中";
      case "polishing":
        return "整え中";
      case "editing":
        return "編集中";
      case "reviewing":
        return "編集結果";
      case "error":
        return "エラー";
      default:
        return "";
    }
  });

  const accentColor = createMemo(() => {
    switch (props.state.phase) {
      case "error":
        return "var(--colors-accent-error)";
      case "reviewing":
        return "var(--colors-accent-success)";
      default:
        return isEdit()
          ? "var(--colors-accent-edit)"
          : "var(--colors-accent-dictate)";
    }
  });

  const truncatedSelection = createMemo(() => {
    const raw = props.state.selectedText?.replace(/\s+/g, " ").trim() ?? "";
    if (raw.length <= 64) return raw;
    return `${raw.slice(0, 64)}…`;
  });

  return (
    <Show when={props.state.visible}>
      <div
        role="status"
        aria-live="polite"
        class={css({
          width: "100%",
          height: "100%",
          display: "flex",
          alignItems: "flex-end",
          justifyContent: "center",
        })}
      >
        <section
          ref={cardEl}
          class={css({
            width: "100%",
            borderRadius: "hud",
            bg: "surface.hud",
            borderWidth: "1px",
            borderStyle: "solid",
            borderColor: "surface.hudBorder",
            backdropFilter: "blur(28px) saturate(180%)",
            boxShadow: "inset 0 1px 0 rgba(255, 255, 255, 0.1)",
            padding: "13px 16px",
            display: "flex",
            flexDirection: "column",
            gap: "9px",
            animation: "hudEnter 120ms ease-out",
          })}
        >
          {/* Minimal single-signal header */}
          <header
            class={css({
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "10px",
              minHeight: "18px",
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
                  width: "7px",
                  height: "7px",
                  borderRadius: "pill",
                  flexShrink: 0,
                })}
                style={{
                  "background-color": accentColor(),
                  animation:
                    props.state.phase === "listening" || isBusy()
                      ? "pulseDot 1.25s ease-in-out infinite"
                      : "none",
                }}
              />
              <span
                class={css({
                  fontSize: "12px",
                  fontWeight: "600",
                  letterSpacing: "0.01em",
                  color: "fg.muted",
                  whiteSpace: "nowrap",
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
                    width: "64px",
                    display: "flex",
                    alignItems: "center",
                  })}
                >
                  <ProgressTrack
                    class={css({
                      width: "100%",
                      height: "3.5px",
                      borderRadius: "pill",
                      bg: "rgba(255, 255, 255, 0.1)",
                      overflow: "hidden",
                      position: "relative",
                    })}
                  >
                    <ProgressIndicator
                      class={css({
                        width: "42%",
                        height: "100%",
                        borderRadius: "pill",
                        animation:
                          "indeterminateSlide 1.05s cubic-bezier(0.4, 0, 0.2, 1) infinite",
                      })}
                      style={{
                        "background-color": accentColor(),
                      }}
                    />
                  </ProgressTrack>
                </Progress>
              </Match>
            </Switch>
          </header>

          {/* Subtle target text reference only while speaking an edit instruction (no box, no left border) */}
          <Show
            when={
              isEdit() &&
              props.state.phase === "listening" &&
              truncatedSelection().length > 0
            }
          >
            <div
              class={css({
                fontSize: "11.5px",
                lineHeight: "1.4",
                color: "fg.subtle",
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              })}
            >
              {truncatedSelection()}
            </div>
          </Show>

          {/* Main transcript / LLM output / error */}
          <div
            ref={transcriptEl}
            class={css({
              minHeight: "26px",
              maxHeight: "148px",
              overflowY: "auto",
              fontSize: "14.5px",
              lineHeight: "1.6",
              color: "fg.primary",
              wordBreak: "break-word",
              paddingRight: "2px",
            })}
          >
            <Switch>
              <Match when={props.state.phase === "error"}>
                <div
                  class={css({
                    padding: "7px 10px",
                    borderRadius: "9px",
                    bg: "accent.errorSoft",
                    color: "accent.error",
                    fontSize: "12.5px",
                    lineHeight: "1.5",
                  })}
                >
                  {props.state.errorMessage ?? "不明なエラーが発生しました"}
                </div>
              </Match>

              <Match
                when={
                  (props.state.phase === "polishing" ||
                    props.state.phase === "editing" ||
                    props.state.phase === "reviewing") &&
                  props.state.llmOutput.length > 0
                }
              >
                <span>{props.state.llmOutput}</span>
              </Match>

              <Match
                when={
                  props.state.committedText.length > 0 ||
                  props.state.provisionalText.length > 0
                }
              >
                <span>{props.state.committedText}</span>
                <Show when={props.state.provisionalText.length > 0}>
                  <span class={css({ color: "fg.provisional" })}>
                    {props.state.provisionalText}
                  </span>
                </Show>
              </Match>

              <Match when={true}>
                <span class={css({ color: "fg.subtle", fontSize: "13.5px" })}>
                  {isEdit() ? "編集指示を話してください…" : "話してください…"}
                </span>
              </Match>
            </Switch>
          </div>
        </section>
      </div>
    </Show>
  );
}
