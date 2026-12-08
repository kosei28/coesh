import { Button } from "@ui-sdk/solid/button";
import { For, Show } from "solid-js";
import { css } from "../../../styled-system/css";
import { formatBytes } from "../../lib/format.ts";
import { ModelRow } from "./ModelRow.tsx";
import {
  buttonRecipe,
  SectionGroup,
  TabContainer,
  TabHeader,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

export function ModelsTab(props: { ctrl: SettingsController }) {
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
              class={buttonRecipe({ variant: "primary" })}
            >
              すべてダウンロード
            </Button>
          </Show>
        }
      />

      <For each={props.ctrl.modelGroups}>
        {(group) => (
          <Show when={group.models.length > 0}>
            <SectionGroup title={group.title}>
              <For each={group.models}>
                {(item, index) => (
                  <ModelRow
                    item={item}
                    showDivider={index() > 0}
                    isConfirmingDelete={props.ctrl.confirmDeleteId() === item.id}
                    isBusy={props.ctrl.busyModelId() === item.id}
                    onActivate={() => props.ctrl.handleActivateModel(item.id)}
                    onDownload={() => props.ctrl.handleDownloadModel(item.id)}
                    onCancel={() => props.ctrl.handleCancelDownload(item.id)}
                    onRequestDelete={() =>
                      props.ctrl.setConfirmDeleteId(item.id)
                    }
                    onCancelDelete={() => props.ctrl.setConfirmDeleteId(null)}
                    onConfirmDelete={(isPartial) =>
                      props.ctrl.handleDeleteModel(item.id, isPartial)
                    }
                  />
                )}
              </For>
            </SectionGroup>
          </Show>
        )}
      </For>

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
            : "モデル未保存"}
        </span>
        <Button
          onClick={() => props.ctrl.handleOpenModelsDir()}
          class={buttonRecipe({ variant: "ghost" })}
        >
          フォルダを開く
        </Button>
      </div>
    </TabContainer>
  );
}
