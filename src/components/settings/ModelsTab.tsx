import {
  AlertDialog,
  AlertDialogBackdrop,
  AlertDialogClose,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@ui-sdk/solid/alert-dialog";
import { Button } from "@ui-sdk/solid/button";
import { createSignal, For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import { formatBytes } from "../../lib/format.ts";
import type {
  ExternalModelConfig,
  ExternalModelKind,
} from "../../types/index.ts";
import { ExternalModelDialog } from "./ExternalModelDialog.tsx";
import {
  CheckIcon,
  DownloadIcon,
  FolderOpenIcon,
  PencilIcon,
  PlusIcon,
  TrashIcon,
} from "./icons.tsx";
import { modelOriginBadgeRecipe, ModelRow } from "./ModelRow.tsx";
import { formatEndpointHost } from "./ModelSelect.tsx";
import {
  buttonRecipe,
  RowDivider,
  SectionGroup,
  statusBadgeRecipe,
  TabContainer,
  TabHeader,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

function ExternalModelRow(props: {
  item: ExternalModelConfig;
  showDivider: boolean;
  isActive: boolean;
  onEdit: () => void;
  onDelete: () => Promise<void>;
}) {
  return (
    <>
      <Show when={props.showDivider}>
        <RowDivider />
      </Show>
      <div
        class={css({
          padding: "13px 16px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "12px",
        })}
      >
        <div
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "3px",
            minWidth: 0,
          })}
        >
          <div
            class={css({
              display: "flex",
              alignItems: "center",
              gap: "7px",
              minWidth: 0,
            })}
          >
            <span
              class={css({
                fontSize: "13px",
                fontWeight: "500",
                color: "fg.primary",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              })}
            >
              {props.item.name}
            </span>
            <span class={modelOriginBadgeRecipe({ origin: "external" })}>
              外部 API
            </span>
          </div>
          <span
            class={css({
              fontSize: "11.5px",
              color: "fg.subtle",
              fontFamily: "mono",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            })}
          >
            {props.item.model} · {formatEndpointHost(props.item.endpoint)}
          </span>
        </div>

        <div
          class={css({
            display: "flex",
            alignItems: "center",
            gap: "6px",
            flexShrink: 0,
          })}
        >
          <Show when={props.isActive}>
            <span class={statusBadgeRecipe({ tone: "primary" })}>
              <CheckIcon size={11} />
              <span>使用中</span>
            </span>
          </Show>

          <Button
            aria-label={`${props.item.name}を編集`}
            onClick={props.onEdit}
            class={buttonRecipe({ variant: "ghost", size: "icon" })}
          >
            <PencilIcon size={13} />
          </Button>

          <AlertDialog
            onOpenChange={(open, details) => {
              if (!open && details.returnValue === "confirm") {
                void props.onDelete();
              }
            }}
          >
            <AlertDialogTrigger
              disabled={props.isActive}
              title={
                props.isActive
                  ? "使用中のモデルは削除できません"
                  : `${props.item.name}を削除`
              }
              aria-label={`${props.item.name}を削除`}
              class={buttonRecipe({ variant: "ghost", size: "icon" })}
            >
              <TrashIcon size={13} />
            </AlertDialogTrigger>
            <AlertDialogBackdrop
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
            <AlertDialogContent
              class={css({
                position: "fixed",
                inset: 0,
                margin: "auto",
                width: "340px",
                maxWidth: "calc(100vw - 32px)",
                height: "fit-content",
                padding: "18px 20px 16px",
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
                  flexDirection: "column",
                  gap: "6px",
                })}
              >
                <AlertDialogTitle
                  class={css({
                    fontSize: "14px",
                    fontWeight: "600",
                    color: "fg.primary",
                    margin: 0,
                  })}
                >
                  外部 API モデルを削除しますか？
                </AlertDialogTitle>
                <AlertDialogDescription
                  class={css({
                    fontSize: "12px",
                    lineHeight: "1.55",
                    color: "fg.muted",
                    margin: 0,
                  })}
                >
                  「{props.item.name}」の接続設定を削除します。
                </AlertDialogDescription>
              </div>
              <div
                class={css({
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "flex-end",
                  gap: "8px",
                })}
              >
                <AlertDialogClose
                  class={buttonRecipe({ variant: "tonal", size: "sm" })}
                >
                  キャンセル
                </AlertDialogClose>
                <AlertDialogClose
                  value="confirm"
                  class={buttonRecipe({ variant: "danger", size: "sm" })}
                >
                  削除する
                </AlertDialogClose>
              </div>
            </AlertDialogContent>
          </AlertDialog>
        </div>
      </div>
    </>
  );
}

export function ModelsTab(props: { ctrl: SettingsController }) {
  const [dialogOpen, setDialogOpen] = createSignal(false);
  const [dialogKind, setDialogKind] = createSignal<ExternalModelKind>("llm");
  const [editingModel, setEditingModel] =
    createSignal<ExternalModelConfig | null>(null);

  const openAddDialog = (kind: ExternalModelKind) => {
    setEditingModel(null);
    setDialogKind(kind);
    setDialogOpen(true);
  };

  const openEditDialog = (item: ExternalModelConfig) => {
    setEditingModel(item);
    setDialogKind(item.kind);
    setDialogOpen(true);
  };

  return (
    <TabContainer>
      <TabHeader
        title="モデル"
        action={
          <Show
            when={
              props.ctrl.setup.needsDownload &&
              !props.ctrl.setup.hasActiveDownloads
            }
          >
            <Button
              onClick={() => props.ctrl.handleDownloadRequired()}
              class={buttonRecipe({ variant: "primary", size: "md" })}
            >
              <DownloadIcon size={13} />
              <span>すべてダウンロード</span>
            </Button>
          </Show>
        }
      />

      <SectionGroup
        title="音声認識（ASR）"
        action={
          <Button
            onClick={() => openAddDialog("asr")}
            class={buttonRecipe({ variant: "tonal", size: "sm" })}
          >
            <PlusIcon size={12} />
            <span>外部 API を追加</span>
          </Button>
        }
      >
        <For each={props.ctrl.asrModels}>
          {(item, index) => (
            <ModelRow
              item={item}
              showDivider={index() > 0}
              isBusy={props.ctrl.busyModelId() === item.id}
              onDownload={() => props.ctrl.handleDownloadModel(item.id)}
              onCancel={() => props.ctrl.handleCancelDownload(item.id)}
              onDelete={(isPartial) =>
                props.ctrl.handleDeleteModel(item.id, isPartial)
              }
            />
          )}
        </For>
        <For each={props.ctrl.externalAsrModels()}>
          {(item, index) => (
            <ExternalModelRow
              item={item}
              showDivider={props.ctrl.asrModels.length > 0 || index() > 0}
              isActive={props.ctrl.isExternalModelActive(item)}
              onEdit={() => openEditDialog(item)}
              onDelete={() => props.ctrl.handleDeleteExternalModel(item.id)}
            />
          )}
        </For>
      </SectionGroup>

      <SectionGroup
        title="LLM"
        caption="使用するモデルは「一般」「LLM」タブから選択できます。"
        action={
          <Button
            onClick={() => openAddDialog("llm")}
            class={buttonRecipe({ variant: "tonal", size: "sm" })}
          >
            <PlusIcon size={12} />
            <span>外部 API を追加</span>
          </Button>
        }
      >
        <For each={props.ctrl.llmModels}>
          {(item, index) => (
            <ModelRow
              item={item}
              showDivider={index() > 0}
              isBusy={props.ctrl.busyModelId() === item.id}
              onDownload={() => props.ctrl.handleDownloadModel(item.id)}
              onCancel={() => props.ctrl.handleCancelDownload(item.id)}
              onDelete={(isPartial) =>
                props.ctrl.handleDeleteModel(item.id, isPartial)
              }
            />
          )}
        </For>
        <For each={props.ctrl.externalLlmModels()}>
          {(item, index) => (
            <ExternalModelRow
              item={item}
              showDivider={props.ctrl.llmModels.length > 0 || index() > 0}
              isActive={props.ctrl.isExternalModelActive(item)}
              onEdit={() => openEditDialog(item)}
              onDelete={() => props.ctrl.handleDeleteExternalModel(item.id)}
            />
          )}
        </For>
      </SectionGroup>

      <div
        class={css({
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 4px",
        })}
      >
        <span
          class={css({
            fontSize: "11.5px",
            color: "fg.subtle",
            fontVariantNumeric: "tabular-nums",
          })}
        >
          {props.ctrl.setup.totalDiskBytes > 0
            ? `ローカル保存済み · ${formatBytes(props.ctrl.setup.totalDiskBytes)}`
            : "ローカルモデル未保存"}
        </span>
        <Button
          onClick={() => props.ctrl.handleOpenModelsDir()}
          class={buttonRecipe({ variant: "ghost", size: "sm" })}
        >
          <FolderOpenIcon size={13} />
          <span>フォルダを開く</span>
        </Button>
      </div>

      <ExternalModelDialog
        open={dialogOpen()}
        kind={dialogKind()}
        editing={editingModel()}
        onClose={() => setDialogOpen(false)}
        onSave={(input) => props.ctrl.handleSaveExternalModel(input)}
      />
    </TabContainer>
  );
}
