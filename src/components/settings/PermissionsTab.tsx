import { Button } from "@ui-sdk/solid/button";
import { For, Show } from "solid-js";
import { PERMISSION_ROWS } from "./constants.ts";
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
            class={buttonRecipe({ variant: "tonal" })}
          >
            再確認
          </Button>
        }
      />

      <SectionGroup
        title="macOS プライバシー設定"
        caption="システム設定で権限をオンにした直後は、macOS の仕様により coesh の再起動が必要になる場合があります。"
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
                      class={buttonRecipe({ variant: "tonal" })}
                    >
                      開く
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
