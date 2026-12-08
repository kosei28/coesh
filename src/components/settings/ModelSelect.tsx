import {
  Select,
  SelectContent,
  SelectGroup,
  SelectGroupLabel,
  SelectItem,
  SelectItemIndicator,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
  type ListData,
} from "@ui-sdk/solid/select";
import { createMemo, For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import type { ExternalModelConfig, ModelCatalogItem } from "../../types/index.ts";
import { CheckIcon, ChevronDownIcon } from "./icons.tsx";

export interface ModelSelectProps {
  ariaLabel: string;
  value: string;
  localModels: readonly ModelCatalogItem[];
  externalModels: readonly ExternalModelConfig[];
  disabled?: boolean;
  onChange: (value: string) => void;
}

const groupLabelClass = css({
  padding: "6px 10px 4px",
  fontSize: "10.5px",
  fontWeight: "600",
  letterSpacing: "0.02em",
  color: "fg.subtle",
});

const itemClass = css({
  padding: "7px 10px",
  borderRadius: "7px",
  fontSize: "12.5px",
  color: "fg.primary",
  cursor: "pointer",
  display: "flex",
  alignItems: "center",
  justifyContent: "space-between",
  gap: "10px",
  outline: "none",
  _highlighted: {
    bg: "surface.control",
  },
  _disabled: {
    opacity: 0.45,
    cursor: "not-allowed",
  },
});

const itemMetaClass = css({
  fontSize: "11px",
  color: "fg.subtle",
  overflow: "hidden",
  textOverflow: "ellipsis",
  whiteSpace: "nowrap",
});

export function formatEndpointHost(endpoint: string): string {
  try {
    return new URL(endpoint).host;
  } catch {
    return endpoint;
  }
}

export function ModelSelect(props: ModelSelectProps) {
  const localItems = createMemo(() =>
    props.localModels.map((m) => ({
      value: `local:${m.id}`,
      label: m.status === "ready" ? m.name : `${m.name}（未ダウンロード）`,
      title: m.name,
      sub: m.status === "ready" ? m.specLabel : "未ダウンロード",
      disabled: m.status !== "ready",
    })),
  );

  const externalItems = createMemo(() =>
    props.externalModels.map((ext) => ({
      value: `ext:${ext.id}`,
      label: ext.name,
      title: ext.name,
      sub: `${ext.model} · ${formatEndpointHost(ext.endpoint)}`,
      disabled: false,
    })),
  );

  const listData = createMemo<ListData>(() => {
    const groups: ListData = [];
    if (localItems().length > 0) {
      groups.push({
        type: "group",
        label: "ローカル",
        items: localItems().map((it) => ({
          value: it.value,
          label: it.label,
          disabled: it.disabled,
        })),
      });
    }
    if (localItems().length > 0 && externalItems().length > 0) {
      groups.push({ type: "separator" });
    }
    if (externalItems().length > 0) {
      groups.push({
        type: "group",
        label: "外部 API",
        items: externalItems().map((it) => ({
          value: it.value,
          label: it.label,
        })),
      });
    }
    return groups;
  });

  return (
    <Select
      value={props.value || null}
      items={listData()}
      disabled={props.disabled}
      placeholder="モデルを選択"
      onValueChange={(val) => {
        if (val) props.onChange(val);
      }}
    >
      <SelectTrigger
        aria-label={props.ariaLabel}
        class={css({
          width: "216px",
          height: "28px",
          padding: "0 10px 0 12px",
          borderRadius: "8px",
          borderWidth: "1px",
          borderStyle: "solid",
          borderColor: "surface.cardBorder",
          bg: "surface.control",
          color: "fg.primary",
          fontSize: "12px",
          fontWeight: "500",
          cursor: "pointer",
          display: "inline-flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "8px",
          transition: "background-color 120ms ease, opacity 120ms ease",
          _hover: { bg: "surface.controlHover" },
          _disabled: { opacity: 0.45, cursor: "not-allowed" },
          _focusVisible: {
            outline: "2px solid",
            outlineColor: "accent.primaryText",
            outlineOffset: "1px",
          },
        })}
      >
        <SelectValue
          class={css({
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            minWidth: 0,
            textAlign: "left",
          })}
        />
        <ChevronDownIcon size={13} class={css({ opacity: 0.65 })} />
      </SelectTrigger>

      <SelectContent
        class={css({
          minWidth: "248px",
          maxWidth: "320px",
          maxHeight: "280px",
          overflowY: "auto",
          padding: "4px",
          borderRadius: "10px",
          border: "1px solid",
          borderColor: "surface.hudBorder",
          bg: "surface.popover",
          boxShadow: "0 14px 32px rgba(0, 0, 0, 0.52)",
          outline: "none",
        })}
      >
        <Show when={localItems().length > 0}>
          <SelectGroup>
            <SelectGroupLabel class={groupLabelClass}>ローカル</SelectGroupLabel>
            <For each={localItems()}>
              {(it) => (
                <SelectItem
                  value={it.value}
                  label={it.label}
                  disabled={it.disabled}
                  class={itemClass}
                >
                  <div
                    class={css({
                      display: "flex",
                      flexDirection: "column",
                      gap: "1px",
                      minWidth: 0,
                    })}
                  >
                    <span
                      class={css({
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      })}
                    >
                      {it.title}
                    </span>
                    <span class={itemMetaClass}>{it.sub}</span>
                  </div>
                  <SelectItemIndicator
                    class={css({
                      color: "accent.primaryText",
                      display: "inline-flex",
                      alignItems: "center",
                      flexShrink: 0,
                    })}
                  >
                    <CheckIcon size={13} />
                  </SelectItemIndicator>
                </SelectItem>
              )}
            </For>
          </SelectGroup>
        </Show>

        <Show when={localItems().length > 0 && externalItems().length > 0}>
          <SelectSeparator
            class={css({
              height: "1px",
              margin: "4px 6px",
              bg: "surface.divider",
            })}
          />
        </Show>

        <Show when={externalItems().length > 0}>
          <SelectGroup>
            <SelectGroupLabel class={groupLabelClass}>外部 API</SelectGroupLabel>
            <For each={externalItems()}>
              {(it) => (
                <SelectItem
                  value={it.value}
                  label={it.label}
                  class={itemClass}
                >
                  <div
                    class={css({
                      display: "flex",
                      flexDirection: "column",
                      gap: "1px",
                      minWidth: 0,
                    })}
                  >
                    <span
                      class={css({
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      })}
                    >
                      {it.title}
                    </span>
                    <span class={itemMetaClass}>{it.sub}</span>
                  </div>
                  <SelectItemIndicator
                    class={css({
                      color: "accent.primaryText",
                      display: "inline-flex",
                      alignItems: "center",
                      flexShrink: 0,
                    })}
                  >
                    <CheckIcon size={13} />
                  </SelectItemIndicator>
                </SelectItem>
              )}
            </For>
          </SelectGroup>
        </Show>
      </SelectContent>
    </Select>
  );
}
