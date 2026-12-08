import { Button } from "@ui-sdk/solid/button";
import {
  SegmentedControl,
  SegmentedControlItem,
} from "@ui-sdk/solid/segmented-control";
import { For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import { BUDGET_PRESETS } from "./constants.ts";
import {
  buttonRecipe,
  NumberStepper,
  PromptEditorField,
  RowDivider,
  SectionGroup,
  SettingRow,
  TabContainer,
  TabHeader,
  ToggleSwitch,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

export function AiTab(props: { ctrl: SettingsController }) {
  return (
    <Show when={props.ctrl.config()}>
      {(cfg) => {
        const budgetPresetValue = () => {
          const v = String(cfg().llm.reasoning_budget_tokens);
          return BUDGET_PRESETS.some((p) => p.value === v) ? v : null;
        };

        return (
          <TabContainer>
            <TabHeader title="AI" />

            <SectionGroup title="整形・Reasoning">
              <SettingRow
                title="入力欄の前後テキストをコンテキストに使う"
                description="カーソルや選択範囲の前後の文章を参照し、用語や文体に合わせて整形・編集します（パスワード欄は除外）"
                right={
                  <ToggleSwitch
                    label="入力欄の前後テキストをコンテキストに使う"
                    checked={cfg().llm.use_surrounding_context}
                    onChange={(checked) =>
                      void props.ctrl.updateLlm({
                        use_surrounding_context: checked,
                      })
                    }
                  />
                }
              />
              <RowDivider />
              <SettingRow
                title="音声入力後に AI で自動整形"
                description="誤変換の修復と自然な句読点調整を行います"
                right={
                  <ToggleSwitch
                    label="音声入力後に AI で自動整形"
                    checked={cfg().llm.polish_dictation}
                    onChange={(checked) =>
                      void props.ctrl.updateLlm({ polish_dictation: checked })
                    }
                  />
                }
              />
              <RowDivider />
              <SettingRow
                title="音声入力後の整形で Reasoning を使う"
                description="オフにすると高速に整形します"
                disabled={!cfg().llm.polish_dictation}
                right={
                  <ToggleSwitch
                    label="音声入力後の整形で Reasoning を使う"
                    checked={cfg().llm.polish_reasoning}
                    disabled={!cfg().llm.polish_dictation}
                    onChange={(checked) =>
                      void props.ctrl.updateLlm({ polish_reasoning: checked })
                    }
                  />
                }
              />
              <RowDivider />
              <SettingRow
                title="AI 編集で Reasoning を使う"
                description="指示の追従精度を高めるため出力前に短く思考します"
                right={
                  <ToggleSwitch
                    label="AI 編集で Reasoning を使う"
                    checked={cfg().llm.edit_reasoning}
                    onChange={(checked) =>
                      void props.ctrl.updateLlm({ edit_reasoning: checked })
                    }
                  />
                }
              />
              <RowDivider />
              <SettingRow
                title="思考トークン上限"
                description="長考しすぎないよう思考を自動で切り上げます"
                right={
                  <div
                    class={css({
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                    })}
                  >
                    <SegmentedControl
                      aria-label="思考トークン上限プリセット"
                      value={budgetPresetValue()}
                      onValueChange={(val) => {
                        if (val === null) return;
                        const num = Number.parseInt(val, 10);
                        if (
                          !Number.isNaN(num) &&
                          num !== cfg().llm.reasoning_budget_tokens
                        ) {
                          void props.ctrl.updateLlm({
                            reasoning_budget_tokens: num,
                          });
                        }
                      }}
                      class={css({
                        display: "inline-flex",
                        padding: "2px",
                        borderRadius: "8px",
                        bg: "surface.field",
                        gap: "2px",
                      })}
                    >
                      <For each={BUDGET_PRESETS}>
                        {(p) => (
                          <SegmentedControlItem
                            value={p.value}
                            class={css({
                              padding: "4px 8px",
                              borderRadius: "6px",
                              border: "none",
                              bg: "transparent",
                              color: "fg.subtle",
                              fontSize: "11px",
                              fontWeight: "500",
                              cursor: "pointer",
                              transition:
                                "background-color 120ms ease, color 120ms ease",
                              _checked: {
                                bg: "surface.controlHover",
                                color: "fg.primary",
                              },
                              _focusVisible: {
                                outline: "2px solid",
                                outlineColor: "accent.primaryText",
                                outlineOffset: "-1px",
                              },
                            })}
                          >
                            {p.label}
                          </SegmentedControlItem>
                        )}
                      </For>
                    </SegmentedControl>

                    <NumberStepper
                      label="思考トークン上限"
                      value={cfg().llm.reasoning_budget_tokens}
                      min={0}
                      max={4096}
                      step={32}
                      onCommit={(val) => {
                        const rounded = Math.round(val);
                        if (rounded !== cfg().llm.reasoning_budget_tokens) {
                          void props.ctrl.updateLlm({
                            reasoning_budget_tokens: rounded,
                          });
                        }
                      }}
                    />
                  </div>
                }
              />
              <RowDivider />
              <SettingRow
                title="Temperature"
                description="低いほど安定し、高いほど表現の幅が広がります（0.0〜2.0）"
                right={
                  <NumberStepper
                    label="Temperature"
                    value={cfg().llm.temperature}
                    min={0}
                    max={2}
                    step={0.05}
                    onCommit={(val) => {
                      const rounded = Math.round(val * 100) / 100;
                      if (rounded !== cfg().llm.temperature) {
                        void props.ctrl.updateLlm({ temperature: rounded });
                      }
                    }}
                  />
                }
              />
            </SectionGroup>

            <SectionGroup
              title="システムプロンプト"
              action={
                <Show when={props.ctrl.promptsDirty()}>
                  <Button
                    onClick={() => props.ctrl.handleSavePrompts()}
                    class={buttonRecipe({ variant: "primary" })}
                  >
                    保存
                  </Button>
                </Show>
              }
            >
              <PromptEditorField
                label="AI 編集用"
                value={props.ctrl.editPromptDraft()}
                onChange={props.ctrl.setEditPromptDraft}
                onReset={() => props.ctrl.handleResetPrompt("edit")}
              />
              <RowDivider />
              <PromptEditorField
                label="音声入力後整形用"
                value={props.ctrl.polishPromptDraft()}
                onChange={props.ctrl.setPolishPromptDraft}
                onReset={() => props.ctrl.handleResetPrompt("polish")}
              />
            </SectionGroup>
          </TabContainer>
        );
      }}
    </Show>
  );
}
