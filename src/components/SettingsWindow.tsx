import { Button } from "@ui-sdk/solid/button";
import {
  Tabs,
  TabsList,
  TabsPanel,
  TabsTab,
  TabsTabIcon,
} from "@ui-sdk/solid/tabs";
import { For, Show } from "solid-js";
import { css } from "../../styled-system/css";
import type { SettingsTabId } from "../types/index.ts";
import { GeneralTab } from "./settings/GeneralTab.tsx";
import { BrandMarkIcon, FileCodeIcon, NavIcon } from "./settings/icons.tsx";
import { LlmTab } from "./settings/LlmTab.tsx";
import { ModelsTab } from "./settings/ModelsTab.tsx";
import { PermissionsTab } from "./settings/PermissionsTab.tsx";
import { buttonRecipe } from "./settings/primitives.tsx";
import { useSettingsController } from "./settings/useSettingsController.ts";

export function SettingsWindow() {
  const ctrl = useSettingsController();

  const navItems: Array<{
    id: SettingsTabId;
    label: string;
    alert?: () => boolean;
  }> = [
    { id: "general", label: "一般" },
    { id: "llm", label: "LLM" },
    { id: "models", label: "モデル", alert: () => ctrl.setup.needsDownload },
    { id: "permissions", label: "権限", alert: ctrl.permissionsMissing },
  ];

  return (
    <Tabs
      value={ctrl.activeTab()}
      orientation="vertical"
      onValueChange={(next) => {
        if (next) ctrl.selectTab(next as SettingsTabId);
      }}
      class={css({
        width: "100%",
        height: "100%",
        bg: "surface.canvas",
        color: "fg.primary",
        display: "flex",
        overflow: "hidden",
        userSelect: "none",
      })}
    >
      <aside
        class={css({
          width: "180px",
          flexShrink: 0,
          bg: "surface.sidebar",
          borderRightWidth: "1px",
          borderRightStyle: "solid",
          borderRightColor: "surface.divider",
          padding: "20px 12px 14px",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
        })}
      >
        <div
          class={css({
            display: "flex",
            flexDirection: "column",
            gap: "18px",
          })}
        >
          <div
            class={css({
              padding: "0 10px",
              display: "flex",
              alignItems: "center",
              gap: "8px",
            })}
          >
            <BrandMarkIcon
              size={15}
              class={css({ color: "accent.primaryText" })}
            />
            <span
              class={css({
                fontSize: "15px",
                fontWeight: "700",
                letterSpacing: "-0.02em",
                color: "fg.primary",
              })}
            >
              coesh
            </span>
          </div>

          <TabsList
            aria-label="設定"
            class={css({
              display: "flex",
              flexDirection: "column",
              gap: "2px",
            })}
          >
            <For each={navItems}>
              {(item) => (
                <TabsTab
                  value={item.id}
                  class={css({
                    width: "100%",
                    padding: "8px 10px",
                    borderRadius: "8px",
                    border: "none",
                    bg: "transparent",
                    color: "fg.muted",
                    fontSize: "13px",
                    fontWeight: "500",
                    textAlign: "left",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    transition: "background-color 120ms ease, color 120ms ease",
                    _selected: {
                      bg: "surface.control",
                      color: "fg.primary",
                    },
                    _focusVisible: {
                      outline: "2px solid",
                      outlineColor: "accent.primaryText",
                      outlineOffset: "-1px",
                    },
                  })}
                >
                  <span
                    class={css({
                      display: "flex",
                      alignItems: "center",
                      gap: "9px",
                    })}
                  >
                    <TabsTabIcon>
                      <NavIcon id={item.id} />
                    </TabsTabIcon>
                    <span>{item.label}</span>
                  </span>
                  <Show when={item.alert?.()}>
                    <span
                      aria-hidden="true"
                      class={css({
                        width: "6px",
                        height: "6px",
                        borderRadius: "pill",
                        bg: "accent.warn",
                      })}
                    />
                  </Show>
                </TabsTab>
              )}
            </For>
          </TabsList>
        </div>

        <Button
          onClick={() => ctrl.handleOpenConfigFile()}
          class={`${buttonRecipe({ variant: "ghost", size: "md" })} ${css({
            width: "100%",
            justifyContent: "flex-start",
            padding: "0 10px",
          })}`}
        >
          <FileCodeIcon size={13} />
          <span>config.json を開く</span>
        </Button>
      </aside>

      <main
        class={css({
          flex: 1,
          minWidth: 0,
          height: "100%",
          overflowY: "auto",
          padding: "26px 28px 56px",
          position: "relative",
        })}
      >
        <Show when={ctrl.saveFeedback()}>
          <div
            role="status"
            class={css({
              position: "fixed",
              bottom: "18px",
              left: "calc(180px + (100% - 180px) / 2)",
              transform: "translateX(-50%)",
              padding: "8px 14px",
              borderRadius: "pill",
              borderWidth: "1px",
              borderStyle: "solid",
              borderColor: "surface.hudBorder",
              bg: "surface.toast",
              color: "fg.primary",
              fontSize: "12px",
              fontWeight: "500",
              display: "inline-flex",
              alignItems: "center",
              gap: "8px",
              boxShadow: "0 10px 28px rgba(0, 0, 0, 0.48)",
              pointerEvents: "none",
              zIndex: 40,
            })}
          >
            <span
              aria-hidden="true"
              class={css({
                width: "6px",
                height: "6px",
                borderRadius: "pill",
                bg: "accent.success",
              })}
            />
            <span>{ctrl.saveFeedback()}</span>
          </div>
        </Show>

        <Show when={ctrl.errorBanner()}>
          <div
            role="alert"
            class={css({
              marginBottom: "16px",
              padding: "10px 14px",
              borderRadius: "10px",
              bg: "accent.errorSoft",
              color: "accent.error",
              fontSize: "12px",
              lineHeight: "1.5",
            })}
          >
            {ctrl.errorBanner()}
          </div>
        </Show>

        <TabsPanel value="general">
          <GeneralTab ctrl={ctrl} />
        </TabsPanel>
        <TabsPanel value="llm">
          <LlmTab ctrl={ctrl} />
        </TabsPanel>
        <TabsPanel value="models">
          <ModelsTab ctrl={ctrl} />
        </TabsPanel>
        <TabsPanel value="permissions">
          <PermissionsTab ctrl={ctrl} />
        </TabsPanel>
      </main>
    </Tabs>
  );
}
