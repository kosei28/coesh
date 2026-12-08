import type { JSX } from "@solidjs/web";
import {
  AccordionHeader,
  AccordionItem,
  AccordionPanel,
  AccordionTrigger,
} from "@ui-sdk/solid/accordion";
import { Button } from "@ui-sdk/solid/button";
import { Field, FieldLabel } from "@ui-sdk/solid/field";
import {
  NumberInput,
  NumberInputControl,
  NumberInputDecrement,
  NumberInputGroup,
  NumberInputIncrement,
} from "@ui-sdk/solid/number-input";
import { Separator } from "@ui-sdk/solid/separator";
import { Switch as UiSwitch, SwitchThumb } from "@ui-sdk/solid/switch";
import { Textarea } from "@ui-sdk/solid/textarea";
import { createEffect, createSignal, Show } from "solid-js";
import { css, cva } from "../../../styled-system/css";
import { CheckIcon, ChevronDownIcon, RotateCcwIcon } from "./icons.tsx";

export const buttonRecipe = cva({
  base: {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "6px",
    border: "none",
    lineHeight: "1",
    whiteSpace: "nowrap",
    cursor: "pointer",
    transition:
      "background-color 120ms ease, color 120ms ease, opacity 120ms ease",
    _focusVisible: {
      outline: "2px solid",
      outlineColor: "accent.primaryText",
      outlineOffset: "1px",
    },
    _disabled: { opacity: 0.4, cursor: "not-allowed" },
  },
  variants: {
    variant: {
      tonal: {
        bg: "surface.control",
        color: "fg.primary",
        fontWeight: "500",
        _hover: { bg: "surface.controlHover" },
      },
      primary: {
        bg: "fg.primary",
        color: "fg.onPrimary",
        fontWeight: "600",
        _hover: { opacity: 0.9 },
      },
      danger: {
        bg: "accent.errorSoft",
        color: "accent.errorText",
        fontWeight: "600",
        _hover: { bg: "accent.errorHover" },
      },
      ghost: {
        bg: "transparent",
        color: "fg.subtle",
        fontWeight: "500",
        _hover: { color: "fg.primary", bg: "surface.subtleHover" },
      },
    },
    size: {
      md: {
        height: "28px",
        padding: "0 12px",
        borderRadius: "8px",
        fontSize: "12px",
      },
      sm: {
        height: "26px",
        padding: "0 10px",
        borderRadius: "7px",
        fontSize: "11.5px",
      },
      icon: {
        width: "26px",
        height: "26px",
        padding: "0",
        borderRadius: "7px",
      },
    },
  },
  defaultVariants: {
    variant: "tonal",
    size: "md",
  },
});

const numberStepperBtnClass = css({
  width: "26px",
  height: "28px",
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
        gap: "22px",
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
        minHeight: "32px",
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
            minHeight: "22px",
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
          borderWidth: "1px",
          borderStyle: "solid",
          borderColor: "surface.cardBorder",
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
    <Separator
      decorative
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
        padding: "13px 16px",
        minHeight: "54px",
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
  disabled?: boolean;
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
      disabled={props.disabled}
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
          height: "28px",
          borderRadius: "8px",
          borderWidth: "1px",
          borderStyle: "solid",
          borderColor: "surface.cardBorder",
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
            width: "46px",
            height: "100%",
            padding: "0 2px",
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

export function PromptAccordionItem(props: {
  value: string;
  label: string;
  description: string;
  draft: string;
  isDirty: boolean;
  disabled?: boolean;
  onChange: (value: string) => void;
  onSave: () => Promise<void>;
  onDiscard: () => void;
  onReset: () => Promise<void>;
}) {
  return (
    <AccordionItem value={props.value} disabled={props.disabled}>
      <AccordionHeader class={css({ margin: 0 })}>
        <AccordionTrigger
          class={css({
            width: "100%",
            padding: "13px 16px",
            minHeight: "54px",
            border: "none",
            bg: "transparent",
            color: "fg.primary",
            textAlign: "left",
            cursor: "pointer",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
            transition: "background-color 120ms ease, opacity 120ms ease",
            _hover: { bg: "surface.subtleHover" },
            _disabled: { opacity: 0.45, cursor: "not-allowed" },
            _focusVisible: {
              outline: "2px solid",
              outlineColor: "accent.primaryText",
              outlineOffset: "-2px",
            },
            "&[data-open] > svg": {
              transform: "rotate(180deg)",
            },
          })}
        >
          <div
            class={css({
              display: "flex",
              flexDirection: "column",
              gap: "2px",
              minWidth: 0,
            })}
          >
            <div
              class={css({
                display: "flex",
                alignItems: "center",
                gap: "8px",
              })}
            >
              <span
                class={css({
                  fontSize: "13px",
                  fontWeight: "500",
                  color: "fg.primary",
                })}
              >
                {props.label}
              </span>
              <Show when={props.isDirty}>
                <span class={statusBadgeRecipe({ tone: "warn" })}>未保存</span>
              </Show>
            </div>
            <span
              class={css({
                fontSize: "11.5px",
                lineHeight: "1.45",
                color: "fg.subtle",
              })}
            >
              {props.description}
            </span>
          </div>
          <ChevronDownIcon
            size={15}
            class={css({
              color: "fg.subtle",
              transition: "transform 160ms ease",
            })}
          />
        </AccordionTrigger>
      </AccordionHeader>

      <AccordionPanel keepMounted>
        <Field
          class={css({
            padding: "2px 16px 16px",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          })}
        >
          <FieldLabel
            class={css({
              position: "absolute",
              width: "1px",
              height: "1px",
              overflow: "hidden",
              clipPath: "inset(50%)",
              whiteSpace: "nowrap",
            })}
          >
            {props.label}
          </FieldLabel>
          <Textarea
            rows={5}
            disabled={props.disabled}
            value={props.draft}
            onValueChange={(val) => props.onChange(val)}
            class={css({
              display: "block",
              width: "100%",
              padding: "10px 12px",
              borderRadius: "9px",
              borderWidth: "1px",
              borderStyle: "solid",
              borderColor: "surface.cardBorder",
              bg: "surface.field",
              color: "fg.primary",
              fontSize: "11.5px",
              lineHeight: "1.6",
              fontFamily: "mono",
              resize: "vertical",
              userSelect: "text",
              outline: "none",
              _focusVisible: {
                borderColor: "accent.primaryText",
                outline: "2px solid",
                outlineColor: "accent.primarySoft",
                outlineOffset: "0px",
              },
            })}
          />
          <div
            class={css({
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "8px",
            })}
          >
            <Button
              disabled={props.disabled}
              onClick={() => props.onReset()}
              class={buttonRecipe({ variant: "ghost", size: "sm" })}
            >
              <RotateCcwIcon size={12} />
              <span>初期値に戻す</span>
            </Button>
            <div
              class={css({
                display: "flex",
                alignItems: "center",
                gap: "6px",
              })}
            >
              <Button
                disabled={props.disabled || !props.isDirty}
                onClick={() => props.onDiscard()}
                class={buttonRecipe({ variant: "ghost", size: "sm" })}
              >
                破棄
              </Button>
              <Button
                disabled={props.disabled || !props.isDirty}
                onClick={() => props.onSave()}
                class={buttonRecipe({ variant: "primary", size: "sm" })}
              >
                <CheckIcon size={12} />
                <span>保存</span>
              </Button>
            </div>
          </div>
        </Field>
      </AccordionPanel>
    </AccordionItem>
  );
}

export const statusBadgeRecipe = cva({
  base: {
    display: "inline-flex",
    alignItems: "center",
    gap: "4px",
    fontSize: "11px",
    fontWeight: "600",
    lineHeight: "1",
    padding: "4px 9px",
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
      warn: {
        bg: "accent.warnSoft",
        color: "accent.warnText",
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
