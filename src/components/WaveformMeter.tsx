import { Repeat } from "solid-js";
import { css } from "../../styled-system/css";
import { token } from "../../styled-system/tokens";
import type { SessionMode } from "../types/index.ts";

interface WaveformMeterProps {
  level: number;
  mode: SessionMode;
}

const BAR_WEIGHTS = [0.36, 0.68, 0.94, 1.0, 0.86, 0.58, 0.32] as const;

export function WaveformMeter(props: WaveformMeterProps) {
  const percent = () => Math.round(Math.max(0, Math.min(1, props.level)) * 100);

  return (
    <div
      role="meter"
      aria-label="マイク入力レベル"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent()}
      class={css({
        display: "inline-flex",
        alignItems: "center",
        gap: "2.5px",
        height: "16px",
        paddingInline: "2px",
      })}
    >
      <Repeat count={BAR_WEIGHTS.length}>
        {(idx) => {
          const barHeight = () => {
            const weight = BAR_WEIGHTS[idx];
            const wave = 0.2 + Math.min(1, props.level * 1.35) * weight * 0.8;
            return `${Math.max(3, Math.round(wave * 16))}px`;
          };
          return (
            <span
              aria-hidden="true"
              class={css({
                display: "block",
                width: "2.5px",
                borderRadius: "pill",
                transition: "height 55ms linear, background-color 160ms ease",
              })}
              style={{
                height: barHeight(),
                "background-color":
                  props.mode === "edit"
                    ? token("colors.accent.edit")
                    : token("colors.accent.dictate"),
              }}
            />
          );
        }}
      </Repeat>
    </div>
  );
}
