import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import {
  createEffect,
  createMemo,
  createSignal,
  Match,
  Show,
  Switch,
} from "solid-js";
import { css } from "../../styled-system/css";
import { token } from "../../styled-system/tokens";
import { updateOverlayCardRect } from "../lib/tauri.ts";
import type { HudState } from "../types/index.ts";
import { WaveformMeter } from "./WaveformMeter.tsx";

interface VoiceHudProps {
  state: HudState;
}

const CJK_OR_JP_RE = /[\u3000-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uFF00-\uFFEF]/;
const LEADING_PUNCT_RE = /^[.,!?;:)\]}،؛؟…»”’]/;

function needsSpaceBetween(left: string, right: string): boolean {
  if (!left || !right) return false;
  const lastChar = left[left.length - 1];
  const firstChar = right[0];
  if (/\s/.test(lastChar) || /\s/.test(firstChar)) return false;
  if (CJK_OR_JP_RE.test(lastChar) || CJK_OR_JP_RE.test(firstChar)) return false;
  if (LEADING_PUNCT_RE.test(firstChar)) return false;
  return true;
}

export function VoiceHud(props: VoiceHudProps) {
  const [cardEl, setCardEl] = createSignal<HTMLElement | undefined>(undefined);
  let transcriptEl: HTMLDivElement | undefined;
  let lastSentRect = "";

  const isEdit = createMemo(() => props.state.mode === "edit");
  const isBusy = createMemo(
    () => props.state.phase === "editing" || props.state.phase === "polishing",
  );

  // Report the card's exact bounding rect to Rust for card-only mouse capture
  // (transparent shadow & upper margins pass clicks through; the NSWindow never resizes).
  const syncCardHitRect = (el: HTMLElement | undefined) => {
    if (!el || !props.state.visible) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const key = `${Math.round(rect.left)},${Math.round(rect.top)},${Math.round(rect.width)},${Math.round(rect.height)}`;
    if (key !== lastSentRect) {
      lastSentRect = key;
      void updateOverlayCardRect(rect.left, rect.top, rect.width, rect.height);
    }
  };

  // Attach a single ResizeObserver whenever the HUD card is visible and mounted.
  createEffect(
    () => [props.state.visible, cardEl()] as const,
    ([visible, el]) => {
      if (!visible) {
        lastSentRect = "";
        return;
      }
      if (!el) return;
      syncCardHitRect(el);
      const rafId = requestAnimationFrame(() => syncCardHitRect(el));
      const observer = new ResizeObserver(() => syncCardHitRect(el));
      observer.observe(el);
      return () => {
        cancelAnimationFrame(rafId);
        observer.disconnect();
      };
    },
  );

  // Keep the transcript scrolled to the latest line whenever displayed text updates.
  createEffect(
    () =>
      [
        props.state.visible,
        props.state.committedText,
        props.state.provisionalText,
        props.state.llmOutput,
      ] as const,
    ([visible]) => {
      if (visible && transcriptEl) {
        transcriptEl.scrollTop = transcriptEl.scrollHeight;
      }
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
        return token("colors.accent.error");
      case "reviewing":
        return token("colors.accent.success");
      default:
        return isEdit()
          ? token("colors.accent.edit")
          : token("colors.accent.dictate");
    }
  });

  // Single persistent context line above the main body:
  // - AI Edit listening: truncated target selection
  // - AI Edit editing / reviewing: spoken edit instruction above the edited result
  // - Dictate polishing: spoken raw transcript subtly above the polished result stream
  const contextSubline = createMemo(() => {
    if (isEdit()) {
      if (props.state.phase === "listening") {
        const raw = props.state.selectedText?.replace(/\s+/g, " ").trim() ?? "";
        return raw.length <= 64 ? raw : `${raw.slice(0, 64)}…`;
      }
      if (props.state.phase === "editing" || props.state.phase === "reviewing") {
        return props.state.committedText.replace(/\s+/g, " ").trim();
      }
      return "";
    }
    if (props.state.phase === "polishing") {
      return props.state.committedText.replace(/\s+/g, " ").trim();
    }
    return "";
  });

  return (
    <Show when={props.state.visible}>
      <div
        role="status"
        aria-live="polite"
        class={css({
          width: "100%",
          height: "100%",
          padding: "32px 36px 44px",
          display: "flex",
          alignItems: "flex-end",
          justifyContent: "center",
        })}
      >
        <section
          ref={setCardEl}
          class={css({
            width: "512px",
            borderRadius: "hud",
            bg: "surface.hud",
            borderWidth: "1px",
            borderStyle: "solid",
            borderColor: "surface.hudBorder",
            backdropFilter: "blur(28px) saturate(180%)",
            boxShadow:
              "0 14px 30px -6px rgba(0, 0, 0, 0.36), 0 4px 10px -2px rgba(0, 0, 0, 0.20), inset 0 1px 0 rgba(255, 255, 255, 0.10)",
            padding: "14px 16px",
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
                      bg: "surface.control",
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

          {/* Context strip (AI Edit selection/instruction, or raw speech during polishing) */}
          <Show when={contextSubline().length > 0}>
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
              {contextSubline()}
            </div>
          </Show>

          {/* Main transcript / LLM output / error */}
          <div
            ref={transcriptEl}
            class={css({
              minHeight: "26px",
              maxHeight: "280px",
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
                  role="alert"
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

              {/* Unified LLM output branch for AI Edit (editing/reviewing) and Dictation polishing */}
              <Match
                when={
                  props.state.phase === "polishing" ||
                  (isEdit() &&
                    (props.state.phase === "editing" ||
                      props.state.phase === "reviewing"))
                }
              >
                <Show
                  when={props.state.llmOutput.length > 0}
                  fallback={
                    <span class={css({ color: "fg.subtle", fontSize: "13.5px" })}>
                      {props.state.isThinking ? "思考中…" : "…"}
                    </span>
                  }
                >
                  <span>{props.state.llmOutput}</span>
                </Show>
              </Match>

              <Match
                when={
                  props.state.committedText.length > 0 ||
                  props.state.provisionalText.length > 0
                }
              >
                <span>{props.state.committedText}</span>
                <Show when={props.state.provisionalText.length > 0}>
                  <Show
                    when={needsSpaceBetween(
                      props.state.committedText,
                      props.state.provisionalText,
                    )}
                  >
                    {" "}
                  </Show>
                  <span
                    class={css({
                      color: "fg.provisional",
                      transition: "color 140ms ease-out",
                    })}
                  >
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
