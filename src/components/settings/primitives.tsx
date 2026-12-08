import type { JSX } from "@solidjs/web";
import { Button } from "@ui-sdk/solid/button";
import { Field, FieldLabel } from "@ui-sdk/solid/field";
import {
  NumberInput,
  NumberInputControl,
  NumberInputDecrement,
  NumberInputGroup,
  NumberInputIncrement,
} from "@ui-sdk/solid/number-input";
import { Switch as UiSwitch, SwitchThumb } from "@ui-sdk/solid/switch";
import { Textarea } from "@ui-sdk/solid/textarea";
import { createEffect, createSignal, Match, Show, Switch } from "solid-js";
import { css, cva } from "../../../styled-system/css";
import type { SettingsTabId } from "../../types/index.ts";

export const buttonRecipe = cva({
  base: {
    border: "none",
    cursor: "pointer",
    transition:
      "background-color 120ms ease, color 120ms ease, opacity 120ms ease",
    _focusVisible: {
      outline: "2px solid",
      outlineColor: "accent.primaryText",
      outlineOffset: "1px",
    },
    _disabled: { opacity: 0.45, cursor: "not-allowed" },
  },
  variants: {
    variant: {
      tonal: {
        padding: "6px 12px",
        borderRadius: "8px",
        bg: "surface.control",
        color: "fg.primary",
        fontSize: "12px",
        fontWeight: "500",
        _hover: { bg: "surface.controlHover" },
      },
      primary: {
        padding: "7px 14px",
        borderRadius: "8px",
        bg: "fg.primary",
        color: "fg.onPrimary",
        fontSize: "12px",
        fontWeight: "600",
        _hover: { opacity: 0.9 },
      },
      danger: {
        padding: "6px 11px",
        borderRadius: "8px",
        bg: "accent.errorSoft",
        color: "accent.errorText",
        fontSize: "12px",
        fontWeight: "600",
        _hover: { bg: "accent.errorHover" },
      },
      ghost: {
        padding: "5px 8px",
        borderRadius: "7px",
        bg: "transparent",
        color: "fg.subtle",
        fontSize: "11.5px",
        fontWeight: "500",
        _hover: { color: "fg.primary", bg: "surface.subtleHover" },
      },
    },
  },
  defaultVariants: {
    variant: "tonal",
  },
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
  _hover: { color: "fg.primary", bg: "surface.subtleHover" },
  _focusVisible: {
    outline: "2px solid",
    outlineColor: "accent.primaryText",
    outlineOffset: "-2px",
  },
  _disabled: { opacity: 0.35, cursor: "not-allowed" },
});

export function TabContainer(props: { children: JSX.Element }) {
  return (
    <div
      class={css({
        display: "flex",
        flexDirection: "column",
        gap: "24px",
      })}
    >
      {props.children}
    </div>
  );
}

export function TabHeader(props: { title: string; action?: JSX.Element }) {
  return (
    <div
      class={css({
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "12px",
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
        {props.title}
      </h1>
      {props.action}
    </div>
  );
}

export function NavIcon(props: { id: SettingsTabId }) {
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
      class={css({ flexShrink: 0, opacity: 0.85 })}
    >
      <Switch>
        <Match when={props.id === "general"}>
          <line x1="4" y1="7" x2="20" y2="7" />
          <circle cx="9" cy="7" r="2" fill="currentColor" stroke="none" />
          <line x1="4" y1="17" x2="20" y2="17" />
          <circle cx="15" cy="17" r="2" fill="currentColor" stroke="none" />
        </Match>
        <Match when={props.id === "ai"}>
          <path d="M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2L12 3z" />
        </Match>
        <Match when={props.id === "models"}>
          <path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z" />
          <path d="m3.3 7 8.7 5 8.7-5" />
          <path d="M12 22V12" />
        </Match>
        <Match when={props.id === "permissions"}>
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
          <path d="m9 12 2 2 4-4" />
        </Match>
      </Switch>
    </svg>
  );
}

export function SectionGroup(props: {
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
          borderRadius: "card",
          bg: "surface.card",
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

export function RowDivider() {
  return (
    <div
      aria-hidden="true"
      class={css({
        height: "1px",
        margin: "0 16px",
        bg: "surface.divider",
      })}
    />
  );
}

export function SettingRow(props: {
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

export function ToggleSwitch(props: {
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
        bg: "surface.controlHover",
        transition: "background-color 140ms ease",
        _checked: { bg: "accent.primary" },
        _focusVisible: {
          outline: "2px solid",
          outlineColor: "accent.primaryText",
          outlineOffset: "2px",
        },
        _disabled: { cursor: "not-allowed" },
      })}
    >
      <SwitchThumb
        class={css({
          width: "16px",
          height: "16px",
          borderRadius: "pill",
          bg: "fg.primary",
          display: "block",
          transform: "translateX(0px)",
          transition: "transform 140ms ease",
          _checked: { transform: "translateX(16px)" },
        })}
      />
    </UiSwitch>
  );
}

export function NumberStepper(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onCommit: (value: number) => void;
}) {
  const [draft, setDraft] = createSignal<number | null>(props.value);
  createEffect(
    () => props.value,
    (v) => {
      setDraft(v);
    },
  );

  return (
    <NumberInput
      value={draft()}
      min={props.min}
      max={props.max}
      step={props.step}
      onValueChange={(val) => setDraft(val)}
      onValueCommit={(val) => {
        if (val !== null) {
          setDraft(val);
          props.onCommit(val);
        } else {
          setDraft(props.value);
        }
      }}
    >
      <NumberInputGroup
        class={css({
          display: "inline-flex",
          alignItems: "center",
          borderRadius: "8px",
          bg: "surface.field",
          overflow: "hidden",
          _focusWithin: {
            outline: "2px solid",
            outlineColor: "accent.primaryText",
            outlineOffset: "1px",
          },
        })}
      >
        <NumberInputDecrement
          aria-label="減らす"
          class={numberStepperBtnClass}
        >
          −
        </NumberInputDecrement>
        <NumberInputControl
          aria-label={props.label}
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
  );
}

export function PromptEditorField(props: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  onReset: () => void | Promise<void>;
}) {
  return (
    <Field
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
        <FieldLabel
          class={css({
            fontSize: "12.5px",
            fontWeight: "500",
            color: "fg.primary",
          })}
        >
          {props.label}
        </FieldLabel>
        <Button
          onClick={() => props.onReset()}
          class={buttonRecipe({ variant: "ghost" })}
        >
          戻す
        </Button>
      </div>
      <Textarea
        rows={4}
        value={props.value}
        onValueChange={(val) => props.onChange(val)}
        class={css({
          width: "100%",
          padding: "10px 12px",
          borderRadius: "9px",
          bg: "surface.field",
          border: "none",
          color: "fg.primary",
          fontSize: "11.5px",
          lineHeight: "1.55",
          fontFamily: "mono",
          resize: "vertical",
          userSelect: "text",
          outline: "none",
          _focusVisible: {
            outline: "2px solid",
            outlineColor: "accent.primaryText",
            outlineOffset: "1px",
          },
        })}
      />
    </Field>
  );
}

export const statusBadgeRecipe = cva({
  base: {
    fontSize: "11px",
    fontWeight: "600",
    padding: "3px 9px",
    borderRadius: "pill",
    whiteSpace: "nowrap",
  },
  variants: {
    tone: {
      primary: {
        bg: "accent.primarySoft",
        color: "accent.primaryText",
      },
      success: {
        bg: "accent.successSoft",
        color: "accent.successText",
      },
      error: {
        bg: "accent.errorSoft",
        color: "accent.errorText",
      },
    },
  },
});

export function PermissionBadge(props: { granted: boolean }) {
  return (
    <span
      class={statusBadgeRecipe({ tone: props.granted ? "success" : "error" })}
    >
      {props.granted ? "許可済み" : "未許可"}
    </span>
  );
}
