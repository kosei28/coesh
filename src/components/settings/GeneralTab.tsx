import { Button } from "@ui-sdk/solid/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectItemIndicator,
  SelectItemText,
  SelectList,
  SelectTrigger,
  SelectValue,
} from "@ui-sdk/solid/select";
import { For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import {
  DEFAULT_CANCEL_SHORTCUT,
  DEFAULT_CONFIRM_SHORTCUT,
  DEFAULT_PTT_SHORTCUT,
  formatShortcut,
  shortcutsEqual,
} from "../../lib/shortcuts.ts";
import type { ShortcutTarget } from "../../types/index.ts";
import { ASR_LANGUAGE_OPTIONS } from "./constants.ts";
import {
  buttonRecipe,
  RowDivider,
  SectionGroup,
  SettingRow,
  TabContainer,
  TabHeader,
  ToggleSwitch,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

export function GeneralTab(props: { ctrl: SettingsController }) {
  return (
    <Show when={props.ctrl.config()}>
      {(cfg) => (
        <TabContainer>
          <TabHeader title="一般" />

          <SectionGroup title="起動">
            <SettingRow
              title="アプリ起動時に設定ウィンドウを開く"
              description="オフにするとメニューバー常駐のみで起動します"
              right={
                <ToggleSwitch
                  label="アプリ起動時に設定ウィンドウを開く"
                  checked={cfg().open_settings_on_startup}
                  onChange={(checked) =>
                    void props.ctrl.persistConfig((prev) => ({
                      ...prev,
                      open_settings_on_startup: checked,
                    }))
                  }
                />
              }
            />
          </SectionGroup>

          <SectionGroup title="音声認識">
            <SettingRow
              title="認識言語"
              description="全 14 言語および自動検出に対応"
              right={
                <Select
                  value={cfg().asr.language ?? "auto"}
                  items={ASR_LANGUAGE_OPTIONS}
                  onValueChange={(val) => {
                    if (!val) return;
                    const nextLang = val === "auto" ? null : val;
                    if (nextLang === (cfg().asr.language ?? null)) return;
                    void props.ctrl.persistConfig((prev) => ({
                      ...prev,
                      asr: { ...prev.asr, language: nextLang },
                    }));
                  }}
                >
                  <SelectTrigger
                    aria-label="認識言語"
                    class={css({
                      minWidth: "188px",
                      padding: "6px 10px 6px 12px",
                      borderRadius: "8px",
                      bg: "surface.control",
                      color: "fg.primary",
                      border: "none",
                      fontSize: "12.5px",
                      fontWeight: "500",
                      cursor: "pointer",
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "8px",
                      transition: "background-color 120ms ease",
                      _hover: { bg: "surface.controlHover" },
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
                      })}
                    />
                    <svg
                      width="13"
                      height="13"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      stroke-width="2"
                      stroke-linecap="round"
                      stroke-linejoin="round"
                      aria-hidden="true"
                      class={css({ opacity: 0.65, flexShrink: 0 })}
                    >
                      <path d="m6 9 6 6 6-6" />
                    </svg>
                  </SelectTrigger>

                  <SelectContent
                    class={css({
                      minWidth: "220px",
                      maxHeight: "260px",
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
                    <SelectList
                      class={css({
                        display: "flex",
                        flexDirection: "column",
                        gap: "1px",
                      })}
                    >
                      <For each={ASR_LANGUAGE_OPTIONS}>
                        {(opt) => (
                          <SelectItem
                            value={opt.value}
                            label={opt.label}
                            class={css({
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
                            })}
                          >
                            <SelectItemText />
                            <SelectItemIndicator
                              class={css({
                                color: "accent.primaryText",
                                fontSize: "12px",
                                fontWeight: "700",
                              })}
                            >
                              ✓
                            </SelectItemIndicator>
                          </SelectItem>
                        )}
                      </For>
                    </SelectList>
                  </SelectContent>
                </Select>
              }
            />
          </SectionGroup>

          <SectionGroup
            title="ショートカット"
            caption="修飾キー単体（右 ⌥ / Fn など）も、キー組み合わせ（⌘ + Return / ⌥ + Space など）もそのまま押して登録できます。"
          >
            <For
              each={[
                {
                  target: "push_to_talk" as ShortcutTarget,
                  title: "Push-to-Talk",
                  description: "押している間、音声入力・AI 編集指示を録音",
                  value: () => cfg().shortcut,
                  defaultValue: DEFAULT_PTT_SHORTCUT,
                },
                {
                  target: "confirm" as ShortcutTarget,
                  title: "編集結果を確定して貼り付け",
                  description: "AI 編集のプレビュー中に確定して挿入",
                  value: () => cfg().confirm_shortcut,
                  defaultValue: DEFAULT_CONFIRM_SHORTCUT,
                },
                {
                  target: "cancel" as ShortcutTarget,
                  title: "キャンセル / 閉じる",
                  description: "録音・整形・AI 編集・レビューを中止",
                  value: () => cfg().cancel_shortcut,
                  defaultValue: DEFAULT_CANCEL_SHORTCUT,
                },
              ]}
            >
              {(row, index) => {
                const isCapturing = () =>
                  props.ctrl.capturingTarget() === row.target;
                const isCustom = () =>
                  !shortcutsEqual(row.value(), row.defaultValue);

                return (
                  <>
                    <Show when={index() > 0}>
                      <RowDivider />
                    </Show>
                    <SettingRow
                      title={row.title}
                      description={row.description}
                      right={
                        <Show
                          when={!isCapturing()}
                          fallback={
                            <>
                              <span
                                class={css({
                                  padding: "5px 10px",
                                  borderRadius: "7px",
                                  bg: "accent.primarySoft",
                                  color: "accent.primaryText",
                                  fontSize: "11.5px",
                                  fontWeight: "600",
                                  whiteSpace: "nowrap",
                                })}
                              >
                                キーを押してください…
                              </span>
                              <Button
                                onClick={() => props.ctrl.handleCancelCapture()}
                                class={buttonRecipe({ variant: "ghost" })}
                              >
                                キャンセル
                              </Button>
                            </>
                          }
                        >
                          <kbd
                            class={css({
                              padding: "5px 10px",
                              borderRadius: "7px",
                              bg: "surface.control",
                              color: "fg.primary",
                              fontFamily: "mono",
                              fontSize: "11.5px",
                              fontWeight: "500",
                              whiteSpace: "nowrap",
                            })}
                          >
                            {formatShortcut(row.value())}
                          </kbd>
                          <Show when={isCustom()}>
                            <Button
                              onClick={() =>
                                props.ctrl.handleResetShortcut(row.target)
                              }
                              class={buttonRecipe({ variant: "ghost" })}
                            >
                              戻す
                            </Button>
                          </Show>
                          <Button
                            onClick={() =>
                              props.ctrl.handleStartCapture(row.target)
                            }
                            class={buttonRecipe({ variant: "tonal" })}
                          >
                            変更
                          </Button>
                        </Show>
                      }
                    />
                  </>
                );
              }}
            </For>
          </SectionGroup>

          <SectionGroup title="テキスト取得・貼り付け">
            <SettingRow
              title="選択テキスト取得のフォールバック"
              description="ブラウザ等で直接取得できない場合、一時的に ⌘C を使用"
              right={
                <ToggleSwitch
                  label="選択テキスト取得のフォールバック"
                  checked={cfg().input.clipboard_fallback_for_selection}
                  onChange={(checked) =>
                    void props.ctrl.persistConfig((prev) => ({
                      ...prev,
                      input: {
                        ...prev.input,
                        clipboard_fallback_for_selection: checked,
                      },
                    }))
                  }
                />
              }
            />
            <RowDivider />
            <SettingRow
              title="貼り付け後にクリップボードを復元"
              description="挿入完了後、元のクリップボード内容を自動で戻します"
              right={
                <ToggleSwitch
                  label="貼り付け後にクリップボードを復元"
                  checked={cfg().input.restore_clipboard}
                  onChange={(checked) =>
                    void props.ctrl.persistConfig((prev) => ({
                      ...prev,
                      input: {
                        ...prev.input,
                        restore_clipboard: checked,
                      },
                    }))
                  }
                />
              }
            />
          </SectionGroup>
        </TabContainer>
      )}
    </Show>
  );
}
