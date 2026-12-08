import {
  Meter,
  MeterIndicator,
  MeterTrack,
} from "@ui-sdk/solid/meter";
import { Repeat } from "solid-js";
import { css } from "../../styled-system/css";

interface WaveformMeterProps {
  level: number;
  mode: "dictate" | "edit";
  active: boolean;
}

const BAR_WEIGHTS = [0.38, 0.65, 0.92, 1.0, 0.84, 0.56, 0.34] as const;

export function WaveformMeter(props: WaveformMeterProps) {
  const percent = () => Math.round(Math.max(0, Math.min(1, props.level)) * 100);

  return (
    <div
      class={css({
        display: "flex",
        alignItems: "center",
        gap: "2",
      })}
    >
      {/* Animated voice activity bars */}
      <div
        aria-hidden="true"
        class={css({
          display: "flex",
          alignItems: "center",
          gap: "2.5px",
          height: "18px",
        })}
      >
        <Repeat count={BAR_WEIGHTS.length}>
          {(idx) => {
            const barHeight = () => {
              if (!props.active) return "3px";
              const weight = BAR_WEIGHTS[idx];
              const wave = 0.18 + Math.min(1, props.level * 1.35) * weight * 0.82;
              return `${Math.max(3, Math.round(wave * 18))}px`;
            };
            return (
              <span
                class={css({
                  display: "block",
                  width: "2.5px",
                  borderRadius: "pill",
                  transition: "height 60ms linear, background-color 180ms ease",
                })}
                style={{
                  height: barHeight(),
                  "background-color":
                    props.mode === "edit"
                      ? "var(--colors-accent-edit)"
                      : "var(--colors-accent-dictate)",
                }}
              />
            );
          }}
        </Repeat>
      </div>

      {/* Accessible @ui-sdk/solid Meter for input level */}
      <Meter
        value={percent()}
        min={0}
        max={100}
        aria-label="Microphone input level"
        class={css({
          display: "flex",
          alignItems: "center",
        })}
      >
        <MeterTrack
          class={css({
            width: "44px",
            height: "4px",
            borderRadius: "pill",
            bg: "surface.inset",
            overflow: "hidden",
          })}
        >
          <MeterIndicator
            class={css({
              height: "100%",
              borderRadius: "pill",
              transition: "width 60ms linear",
            })}
            style={{
              "background-color":
                props.mode === "edit"
                  ? "var(--colors-accent-edit)"
                  : "var(--colors-accent-dictate)",
            }}
          />
        </MeterTrack>
      </Meter>
    </div>
  );
}
