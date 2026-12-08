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
import { CheckIcon, ChevronDownIcon, RotateCcwIcon } from "./icons.tsx";
import { ModelSelect } from "./ModelSelect.tsx";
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
              title="ログイン時に自動起動"
              description={
                props.ctrl.launchAtLogin() === "requires_approval"
                  ? "システム設定の「ログイン項目」で許可が必要です"
                  : "macOS にログインしたとき自動で起動します"
              }
              right={
                <ToggleSwitch
                  label="ログイン時に自動起動"
                  checked={props.ctrl.launchAtLogin() !== "disabled"}
                  disabled={props.ctrl.launchAtLoginBusy()}
                  onChange={(checked) =>
                    void props.ctrl.handleToggleLaunchAtLogin(checked)
                  }
                />
              }
            />
            <RowDivider />
            <SettingRow
              title="起動時に設定を開く"
              description="オフにするとメニューバーのみで起動します"
              right={
                <ToggleSwitch
                  label="起動時に設定を開く"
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
              title="使用モデル"
              description="音声の文字起こしに使うモデルを選びます"
              right={
                <ModelSelect
                  ariaLabel="音声認識モデル"
                  value={props.ctrl.selectedAsrModelValue()}
                  localModels={props.ctrl.asrModels}
                  externalModels={props.ctrl.externalAsrModels()}
                  disabled={props.ctrl.busyModelId() !== null}
                  onChange={(val) => void props.ctrl.handleSelectAsrModel(val)}
                />
              }
            />
            <RowDivider />
            <SettingRow
              title="言語"
              description="自動検出または使用する言語を指定します"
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
                    aria-label="言語"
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
                    <ChevronDownIcon
                      size={13}
                      class={css({ opacity: 0.65 })}
                    />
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
                                display: "inline-flex",
                                alignItems: "center",
                              })}
                            >
                              <CheckIcon size={13} />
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
            caption="修飾キー単体（右 ⌥ や Fn など）またはキーの組み合わせで登録できます。"
          >
            <For
              each={[
                {
                  target: "push_to_talk" as ShortcutTarget,
                  title: "Push-to-Talk",
                  description: "押している間だけ録音します",
                  value: () => cfg().shortcut,
                  defaultValue: DEFAULT_PTT_SHORTCUT,
                },
                {
                  target: "confirm" as ShortcutTarget,
                  title: "編集を確定",
                  description: "プレビュー中の編集結果を反映します",
                  value: () => cfg().confirm_shortcut,
                  defaultValue: DEFAULT_CONFIRM_SHORTCUT,
                },
                {
                  target: "cancel" as ShortcutTarget,
                  title: "キャンセル",
                  description: "録音や編集中に操作を中止します",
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
                                  display: "inline-flex",
                                  alignItems: "center",
                                  height: "26px",
                                  padding: "0 10px",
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
                                class={buttonRecipe({
                                  variant: "ghost",
                                  size: "sm",
                                })}
                              >
                                キャンセル
                              </Button>
                            </>
                          }
                        >
                          <kbd
                            class={css({
                              display: "inline-flex",
                              alignItems: "center",
                              height: "26px",
                              padding: "0 10px",
                              borderRadius: "7px",
                              borderWidth: "1px",
                              borderStyle: "solid",
                              borderColor: "surface.cardBorder",
                              bg: "surface.control",
                              boxShadow: "inset 0 -1px 0 rgba(0, 0, 0, 0.35)",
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
                              aria-label={`${row.title}を初期値に戻す`}
                              onClick={() =>
                                props.ctrl.handleResetShortcut(row.target)
                              }
                              class={buttonRecipe({
                                variant: "ghost",
                                size: "icon",
                              })}
                            >
                              <RotateCcwIcon size={12} />
                            </Button>
                          </Show>
                          <Button
                            onClick={() =>
                              props.ctrl.handleStartCapture(row.target)
                            }
                            class={buttonRecipe({
                              variant: "tonal",
                              size: "sm",
                            })}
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

          <SectionGroup title="テキスト入力">
            <SettingRow
              title="クリップボードを経由する"
              description="直接読み書きできないアプリで、一時的にクリップボードを使用します"
              right={
                <ToggleSwitch
                  label="クリップボードを経由する"
                  checked={cfg().input.use_clipboard_fallback}
                  onChange={(checked) =>
                    void props.ctrl.persistConfig((prev) => ({
                      ...prev,
                      input: {
                        ...prev.input,
                        use_clipboard_fallback: checked,
                      },
                    }))
                  }
                />
              }
            />
            <RowDivider />
            <SettingRow
              title="元のクリップボードを復元"
              description="クリップボードを使用したあと、元の内容に戻します"
              disabled={!cfg().input.use_clipboard_fallback}
              right={
                <ToggleSwitch
                  label="元のクリップボードを復元"
                  checked={cfg().input.restore_clipboard}
                  disabled={!cfg().input.use_clipboard_fallback}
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
