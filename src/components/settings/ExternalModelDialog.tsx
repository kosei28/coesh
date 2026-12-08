import { Button } from "@ui-sdk/solid/button";
import {
  Dialog,
  DialogBackdrop,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@ui-sdk/solid/dialog";
import { Field, FieldLabel } from "@ui-sdk/solid/field";
import { Input } from "@ui-sdk/solid/input";
import {
  PasswordInput,
  PasswordInputControl,
  PasswordInputToggle,
} from "@ui-sdk/solid/password-input";
import { createEffect, createSignal } from "solid-js";
import { css } from "../../../styled-system/css";
import type {
  ExternalModelConfig,
  ExternalModelKind,
} from "../../types/index.ts";
import { CheckIcon, EyeIcon, EyeOffIcon, XIcon } from "./icons.tsx";
import { buttonRecipe } from "./primitives.tsx";
import type { ExternalModelInput } from "./useSettingsController.ts";

const fieldStackClass = css({
  display: "flex",
  flexDirection: "column",
  gap: "5px",
});

const fieldLabelClass = css({
  fontSize: "12px",
  fontWeight: "500",
  color: "fg.muted",
});

const textInputClass = css({
  display: "block",
  width: "100%",
  height: "32px",
  padding: "0 11px",
  borderRadius: "8px",
  borderWidth: "1px",
  borderStyle: "solid",
  borderColor: "surface.cardBorder",
  bg: "surface.field",
  color: "fg.primary",
  fontSize: "12px",
  userSelect: "text",
  outline: "none",
  _placeholder: { color: "fg.subtle" },
  _focusVisible: {
    borderColor: "accent.primaryText",
    outline: "2px solid",
    outlineColor: "accent.primarySoft",
    outlineOffset: "0px",
  },
});

const monoInputClass = `${textInputClass} ${css({ fontFamily: "mono" })}`;

export interface ExternalModelDialogProps {
  open: boolean;
  kind: ExternalModelKind;
  editing: ExternalModelConfig | null;
  onClose: () => void;
  onSave: (input: ExternalModelInput) => Promise<boolean>;
}

export function ExternalModelDialog(props: ExternalModelDialogProps) {
  const [name, setName] = createSignal("");
  const [endpoint, setEndpoint] = createSignal("");
  const [model, setModel] = createSignal("");
  const [apiKey, setApiKey] = createSignal("");
  const [saving, setSaving] = createSignal(false);

  const effectiveKind = (): ExternalModelKind =>
    props.editing ? props.editing.kind : props.kind;

  createEffect(
    () => [props.open, props.editing] as const,
    ([isOpen, item]) => {
      if (!isOpen) return;
      if (item) {
        setName(item.name);
        setEndpoint(item.endpoint);
        setModel(item.model);
        setApiKey(item.api_key ?? "");
      } else {
        setName("");
        setEndpoint("");
        setModel("");
        setApiKey("");
      }
      setSaving(false);
    },
  );

  const titleText = () => {
    const scope = effectiveKind() === "asr" ? "音声認識（ASR）" : "LLM";
    return props.editing
      ? `${scope}の外部 API モデルを編集`
      : `${scope}の外部 API モデルを追加`;
  };

  const canSubmit = () =>
    !saving() && endpoint().trim().length > 0 && model().trim().length > 0;

  const handleSubmit = async (e: SubmitEvent) => {
    e.preventDefault();
    if (!canSubmit()) return;
    setSaving(true);
    try {
      const ok = await props.onSave({
        id: props.editing?.id,
        kind: effectiveKind(),
        name: name(),
        endpoint: endpoint(),
        model: model(),
        apiKey: apiKey(),
      });
      if (ok) props.onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={props.open}
      onOpenChange={(next) => {
        if (!next) props.onClose();
      }}
    >
      <DialogBackdrop
        class={css({
          position: "fixed",
          inset: 0,
          width: "auto",
          height: "auto",
          margin: 0,
          padding: 0,
          border: "none",
          bg: "surface.backdrop",
          backdropFilter: "blur(4px)",
        })}
      />
      <DialogContent
        class={css({
          position: "fixed",
          inset: 0,
          margin: "auto",
          width: "420px",
          maxWidth: "calc(100vw - 32px)",
          height: "fit-content",
          padding: "18px 20px 18px",
          borderRadius: "card",
          bg: "surface.popover",
          borderWidth: "1px",
          borderStyle: "solid",
          borderColor: "surface.hudBorder",
          boxShadow: "0 20px 48px rgba(0, 0, 0, 0.56)",
          display: "flex",
          flexDirection: "column",
          gap: "14px",
          outline: "none",
        })}
      >
        <div
          class={css({
            display: "flex",
            alignItems: "flex-start",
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
            <DialogTitle
              class={css({
                fontSize: "14.5px",
                fontWeight: "600",
                color: "fg.primary",
                margin: 0,
              })}
            >
              {titleText()}
            </DialogTitle>
            <DialogDescription
              class={css({
                fontSize: "11.5px",
                lineHeight: "1.5",
                color: "fg.subtle",
                margin: 0,
              })}
            >
              OpenAI 互換 API（OpenAI、Ollama、LM Studio など）の接続先を指定します。
            </DialogDescription>
          </div>
          <DialogClose
            aria-label="閉じる"
            class={buttonRecipe({ variant: "ghost", size: "icon" })}
          >
            <XIcon size={14} />
          </DialogClose>
        </div>

        <form
          onSubmit={(e) => void handleSubmit(e)}
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "12px",
          })}
        >
          <Field class={fieldStackClass}>
            <FieldLabel class={fieldLabelClass}>表示名（任意）</FieldLabel>
            <Input
              value={name()}
              placeholder="未入力の場合はモデル名を使用"
              onValueChange={(val) => setName(val)}
              class={textInputClass}
            />
          </Field>

          <Field class={fieldStackClass}>
            <FieldLabel class={fieldLabelClass}>エンドポイント URL</FieldLabel>
            <Input
              type="url"
              required
              value={endpoint()}
              placeholder="https://api.openai.com"
              onValueChange={(val) => setEndpoint(val)}
              class={monoInputClass}
            />
          </Field>

          <Field class={fieldStackClass}>
            <FieldLabel class={fieldLabelClass}>モデル名</FieldLabel>
            <Input
              required
              value={model()}
              placeholder={
                effectiveKind() === "asr" ? "whisper-1" : "gpt-4o-mini"
              }
              onValueChange={(val) => setModel(val)}
              class={monoInputClass}
            />
          </Field>

          <Field class={fieldStackClass}>
            <FieldLabel class={fieldLabelClass}>API キー（任意）</FieldLabel>
            <PasswordInput
              value={apiKey()}
              onValueChange={(val) => setApiKey(val)}
              class={css({
                position: "relative",
                display: "flex",
                alignItems: "center",
              })}
            >
              <PasswordInputControl
                placeholder="sk-..."
                class={`${monoInputClass} ${css({ paddingRight: "34px" })}`}
              />
              <PasswordInputToggle
                aria-label="API キーを表示切替"
                class={css({
                  position: "absolute",
                  right: "4px",
                  width: "24px",
                  height: "24px",
                  border: "none",
                  borderRadius: "6px",
                  bg: "transparent",
                  color: "fg.subtle",
                  cursor: "pointer",
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  transition: "color 120ms ease, background-color 120ms ease",
                  _hover: { color: "fg.primary", bg: "surface.subtleHover" },
                  _focusVisible: {
                    outline: "2px solid",
                    outlineColor: "accent.primaryText",
                    outlineOffset: "-1px",
                  },
                })}
              >
                {(state) =>
                  state.visible ? (
                    <EyeOffIcon size={13} />
                  ) : (
                    <EyeIcon size={13} />
                  )
                }
              </PasswordInputToggle>
            </PasswordInput>
          </Field>

          <div
            class={css({
              display: "flex",
              alignItems: "center",
              justifyContent: "flex-end",
              gap: "8px",
              paddingTop: "4px",
            })}
          >
            <DialogClose class={buttonRecipe({ variant: "tonal", size: "md" })}>
              キャンセル
            </DialogClose>
            <Button
              type="submit"
              disabled={!canSubmit()}
              class={buttonRecipe({ variant: "primary", size: "md" })}
            >
              <CheckIcon size={12} />
              <span>{props.editing ? "保存" : "追加"}</span>
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
