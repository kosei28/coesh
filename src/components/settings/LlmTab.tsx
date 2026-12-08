import { Accordion } from "@ui-sdk/solid/accordion";
import { Button } from "@ui-sdk/solid/button";
import {
  SegmentedControl,
  SegmentedControlItem,
} from "@ui-sdk/solid/segmented-control";
import { For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import type {
  ExternalModelConfig,
  ModelCatalogItem,
} from "../../types/index.ts";
import { BUDGET_PRESETS } from "./constants.ts";
import { ModelSelect } from "./ModelSelect.tsx";
import {
  buttonRecipe,
  NumberStepper,
  PromptAccordionItem,
  RowDivider,
  SectionGroup,
  SettingRow,
  TabContainer,
  TabHeader,
  ToggleSwitch,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

interface LlmModeSectionProps {
  sectionTitle: string;
  toggleTitle: string;
  toggleDescription: string;
  modelDescription: string;
  reasoningDescription: string;
  promptValue: string;
  promptDescription: string;
  hasAnyLlm: boolean;
  modelReady: boolean;
  modelValue: string;
  localModels: readonly ModelCatalogItem[];
  externalModels: readonly ExternalModelConfig[];
  modelSelectBusy: boolean;
  enabled: boolean;
  useContext: boolean;
  reasoning: boolean;
  budgetTokens: number;
  temperature: number;
  promptDraft: string;
  promptDirty: boolean;
  onSelectModel: (value: string) => void;
  onToggleEnabled: (checked: boolean) => void;
  onToggleContext: (checked: boolean) => void;
  onToggleReasoning: (checked: boolean) => void;
  onChangeBudget: (tokens: number) => void;
  onChangeTemperature: (temp: number) => void;
  onChangePrompt: (text: string) => void;
  onSavePrompt: () => Promise<void>;
  onDiscardPrompt: () => void;
  onResetPrompt: () => Promise<void>;
}

function LlmModeSection(props: LlmModeSectionProps) {
  const modeActive = () => props.modelReady && props.enabled;
  const budgetActive = () => modeActive() && props.reasoning;
  const budgetPresetValue = () => {
    const v = String(props.budgetTokens);
    return BUDGET_PRESETS.some((p) => p.value === v) ? v : null;
  };

  return (
    <SectionGroup title={props.sectionTitle}>
      <SettingRow
        title={props.toggleTitle}
        description={props.toggleDescription}
        disabled={!props.modelReady}
        right={
          <ToggleSwitch
            label={props.toggleTitle}
            checked={props.enabled}
            disabled={!props.modelReady}
            onChange={props.onToggleEnabled}
          />
        }
      />
      <RowDivider />
      <SettingRow
        title="使用モデル"
        description={props.modelDescription}
        disabled={!props.hasAnyLlm}
        right={
          <ModelSelect
            ariaLabel={`${props.sectionTitle}の使用モデル`}
            value={props.modelValue}
            localModels={props.localModels}
            externalModels={props.externalModels}
            disabled={!props.hasAnyLlm || props.modelSelectBusy}
            onChange={props.onSelectModel}
          />
        }
      />
      <RowDivider />
      <SettingRow
        title="前後の文章を参照"
        description="カーソル周辺の文脈を踏まえて出力します（パスワード欄を除く）"
        disabled={!modeActive()}
        right={
          <ToggleSwitch
            label={`${props.sectionTitle}で前後の文章を参照`}
            checked={props.useContext}
            disabled={!modeActive()}
            onChange={props.onToggleContext}
          />
        }
      />
      <RowDivider />
      <SettingRow
        title="Reasoning を使う"
        description={props.reasoningDescription}
        disabled={!modeActive()}
        right={
          <ToggleSwitch
            label={`${props.sectionTitle}で Reasoning を使う`}
            checked={props.reasoning}
            disabled={!modeActive()}
            onChange={props.onToggleReasoning}
          />
        }
      />
      <RowDivider />
      <SettingRow
        title="思考トークン上限"
        description="思考が長くなりすぎないよう自動で切り上げます"
        disabled={!budgetActive()}
        right={
          <div
            class={css({
              display: "flex",
              alignItems: "center",
              gap: "8px",
            })}
          >
            <SegmentedControl
              aria-label={`${props.sectionTitle}の思考トークン上限プリセット`}
              value={budgetPresetValue()}
              disabled={!budgetActive()}
              onValueChange={(val) => {
                if (val === null) return;
                const num = Number.parseInt(val, 10);
                if (!Number.isNaN(num) && num !== props.budgetTokens) {
                  props.onChangeBudget(num);
                }
              }}
              class={css({
                display: "inline-flex",
                alignItems: "center",
                height: "28px",
                padding: "2px",
                borderRadius: "8px",
                borderWidth: "1px",
                borderStyle: "solid",
                borderColor: "surface.cardBorder",
                bg: "surface.field",
                gap: "2px",
              })}
            >
              <For each={BUDGET_PRESETS}>
                {(p) => (
                  <SegmentedControlItem
                    value={p.value}
                    class={css({
                      height: "22px",
                      padding: "0 8px",
                      borderRadius: "6px",
                      border: "none",
                      bg: "transparent",
                      color: "fg.subtle",
                      fontSize: "11px",
                      fontWeight: "500",
                      lineHeight: "1",
                      cursor: "pointer",
                      display: "inline-flex",
                      alignItems: "center",
                      transition:
                        "background-color 120ms ease, color 120ms ease",
                      _checked: {
                        bg: "surface.controlHover",
                        color: "fg.primary",
                      },
                      _disabled: { cursor: "not-allowed" },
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
              label={`${props.sectionTitle}の思考トークン上限`}
              value={props.budgetTokens}
              min={0}
              max={4096}
              step={32}
              disabled={!budgetActive()}
              onCommit={(val) => {
                const rounded = Math.round(val);
                if (rounded !== props.budgetTokens) {
                  props.onChangeBudget(rounded);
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
        disabled={!modeActive()}
        right={
          <NumberStepper
            label={`${props.sectionTitle}の Temperature`}
            value={props.temperature}
            min={0}
            max={2}
            step={0.05}
            disabled={!modeActive()}
            onCommit={(val) => {
              const rounded = Math.round(val * 100) / 100;
              if (rounded !== props.temperature) {
                props.onChangeTemperature(rounded);
              }
            }}
          />
        }
      />
      <RowDivider />
      <Accordion>
        <PromptAccordionItem
          value={props.promptValue}
          label="システムプロンプト"
          description={props.promptDescription}
          draft={props.promptDraft}
          isDirty={props.promptDirty}
          disabled={!modeActive()}
          onChange={props.onChangePrompt}
          onSave={props.onSavePrompt}
          onDiscard={props.onDiscardPrompt}
          onReset={props.onResetPrompt}
        />
      </Accordion>
    </SectionGroup>
  );
}

export function LlmTab(props: { ctrl: SettingsController }) {
  return (
    <Show when={props.ctrl.config()}>
      {(cfg) => {
        const hasAnyLlm = () => props.ctrl.hasAnyAvailableLlm();
        const busy = () => props.ctrl.busyModelId() !== null;

        return (
          <TabContainer>
            <TabHeader title="LLM" />

            <Show when={!hasAnyLlm()}>
              <div
                class={css({
                  padding: "12px 14px",
                  borderRadius: "card",
                  borderWidth: "1px",
                  borderStyle: "solid",
                  borderColor: "surface.cardBorder",
                  bg: "surface.card",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "12px",
                })}
              >
                <span
                  class={css({
                    fontSize: "12px",
                    lineHeight: "1.5",
                    color: "fg.muted",
                  })}
                >
                  LLM 機能を使うには、ローカルモデルをダウンロードするか、外部 API モデルを追加してください。
                </span>
                <Button
                  onClick={() => props.ctrl.selectTab("models")}
                  class={buttonRecipe({ variant: "tonal", size: "sm" })}
                >
                  モデル管理へ
                </Button>
              </div>
            </Show>

            <LlmModeSection
              sectionTitle="音声入力の整形"
              toggleTitle="音声入力を自動で整形"
              toggleDescription="認識したテキストを LLM で整えてから入力します"
              modelDescription="音声入力の整形に使うモデルを選びます"
              reasoningDescription="オフにするとより高速に出力します"
              promptValue="polish"
              promptDescription="音声入力したテキストの整形に使います"
              hasAnyLlm={hasAnyLlm()}
              modelReady={props.ctrl.polishModelReady()}
              modelValue={props.ctrl.selectedPolishModelValue()}
              localModels={props.ctrl.llmModels}
              externalModels={props.ctrl.externalLlmModels()}
              modelSelectBusy={busy()}
              enabled={cfg().llm.polish_dictation}
              useContext={cfg().llm.polish_use_surrounding_context}
              reasoning={cfg().llm.polish_reasoning}
              budgetTokens={cfg().llm.polish_reasoning_budget_tokens}
              temperature={cfg().llm.polish_temperature}
              promptDraft={props.ctrl.polishPromptDraft()}
              promptDirty={props.ctrl.polishPromptDirty()}
              onSelectModel={(val) =>
                void props.ctrl.handleSelectLlmModel("polish", val)
              }
              onToggleEnabled={(checked) =>
                void props.ctrl.updateLlm({ polish_dictation: checked })
              }
              onToggleContext={(checked) =>
                void props.ctrl.updateLlm({
                  polish_use_surrounding_context: checked,
                })
              }
              onToggleReasoning={(checked) =>
                void props.ctrl.updateLlm({ polish_reasoning: checked })
              }
              onChangeBudget={(tokens) =>
                void props.ctrl.updateLlm({
                  polish_reasoning_budget_tokens: tokens,
                })
              }
              onChangeTemperature={(temp) =>
                void props.ctrl.updateLlm({ polish_temperature: temp })
              }
              onChangePrompt={props.ctrl.setPolishPromptDraft}
              onSavePrompt={() => props.ctrl.handleSavePrompt("polish")}
              onDiscardPrompt={() => props.ctrl.handleDiscardPrompt("polish")}
              onResetPrompt={() => props.ctrl.handleResetPrompt("polish")}
            />

            <LlmModeSection
              sectionTitle="テキスト編集"
              toggleTitle="選択テキストを音声で編集"
              toggleDescription="テキストを選択した状態で話しかけると LLM で書き換えます"
              modelDescription="選択テキストの編集に使うモデルを選びます"
              reasoningDescription="出力前に短く思考して指示への追従を高めます"
              promptValue="edit"
              promptDescription="選択中のテキストに対する音声編集に使います"
              hasAnyLlm={hasAnyLlm()}
              modelReady={props.ctrl.editModelReady()}
              modelValue={props.ctrl.selectedEditModelValue()}
              localModels={props.ctrl.llmModels}
              externalModels={props.ctrl.externalLlmModels()}
              modelSelectBusy={busy()}
              enabled={cfg().llm.edit_enabled}
              useContext={cfg().llm.edit_use_surrounding_context}
              reasoning={cfg().llm.edit_reasoning}
              budgetTokens={cfg().llm.edit_reasoning_budget_tokens}
              temperature={cfg().llm.edit_temperature}
              promptDraft={props.ctrl.editPromptDraft()}
              promptDirty={props.ctrl.editPromptDirty()}
              onSelectModel={(val) =>
                void props.ctrl.handleSelectLlmModel("edit", val)
              }
              onToggleEnabled={(checked) =>
                void props.ctrl.updateLlm({ edit_enabled: checked })
              }
              onToggleContext={(checked) =>
                void props.ctrl.updateLlm({
                  edit_use_surrounding_context: checked,
                })
              }
              onToggleReasoning={(checked) =>
                void props.ctrl.updateLlm({ edit_reasoning: checked })
              }
              onChangeBudget={(tokens) =>
                void props.ctrl.updateLlm({
                  edit_reasoning_budget_tokens: tokens,
                })
              }
              onChangeTemperature={(temp) =>
                void props.ctrl.updateLlm({ edit_temperature: temp })
              }
              onChangePrompt={props.ctrl.setEditPromptDraft}
              onSavePrompt={() => props.ctrl.handleSavePrompt("edit")}
              onDiscardPrompt={() => props.ctrl.handleDiscardPrompt("edit")}
              onResetPrompt={() => props.ctrl.handleResetPrompt("edit")}
            />
          </TabContainer>
        );
      }}
    </Show>
  );
}
