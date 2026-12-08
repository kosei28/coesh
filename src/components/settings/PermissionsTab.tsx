import { Button } from "@ui-sdk/solid/button";
import { For, Show } from "solid-js";
import { PERMISSION_ROWS } from "./constants.ts";
import { ExternalLinkIcon, RefreshCwIcon } from "./icons.tsx";
import {
  buttonRecipe,
  PermissionBadge,
  RowDivider,
  SectionGroup,
  SettingRow,
  TabContainer,
  TabHeader,
} from "./primitives.tsx";
import type { SettingsController } from "./useSettingsController.ts";

export function PermissionsTab(props: { ctrl: SettingsController }) {
  return (
    <TabContainer>
      <TabHeader
        title="権限"
        action={
          <Button
            onClick={() => props.ctrl.handleRefreshPermissions()}
            class={buttonRecipe({ variant: "tonal", size: "md" })}
          >
            <RefreshCwIcon size={12} />
            <span>再確認</span>
          </Button>
        }
      />

      <SectionGroup
        title="macOS の権限"
        caption="権限を許可した直後は、反映のために coesh の再起動が必要な場合があります。"
      >
        <For each={PERMISSION_ROWS}>
          {(row, index) => (
            <>
              <Show when={index() > 0}>
                <RowDivider />
              </Show>
              <SettingRow
                title={row.title}
                description={row.description}
                right={
                  <>
                    <PermissionBadge
                      granted={props.ctrl.permissions()[row.section]}
                    />
                    <Button
                      onClick={() =>
                        props.ctrl.handleOpenPermissionSettings(row.section)
                      }
                      class={buttonRecipe({ variant: "tonal", size: "sm" })}
                    >
                      <span>開く</span>
                      <ExternalLinkIcon size={11} />
                    </Button>
                  </>
                }
              />
            </>
          )}
        </For>
      </SectionGroup>
    </TabContainer>
  );
}
