import { Button } from "@ui-sdk/solid/button";
import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import { Show } from "solid-js";
import { css } from "../../../styled-system/css";
import { token } from "../../../styled-system/tokens";
import {
  formatBytes,
  modelPercent,
  shortModelSizeTag,
} from "../../lib/format.ts";
import type { ModelCatalogItem } from "../../types/index.ts";
import {
  buttonRecipe,
  RowDivider,
  statusBadgeRecipe,
} from "./primitives.tsx";

interface ModelRowProps {
  item: ModelCatalogItem;
  showDivider: boolean;
  isConfirmingDelete: boolean;
  isBusy: boolean;
  onActivate: () => Promise<void>;
  onDownload: () => Promise<void>;
  onCancel: () => Promise<void>;
  onRequestDelete: () => void;
  onCancelDelete: () => void;
  onConfirmDelete: (isPartial: boolean) => Promise<void>;
}

export function ModelRow(props: ModelRowProps) {
  const isDownloading = () => props.item.status === "downloading";
  const hasPartial = () =>
    props.item.status !== "ready" && props.item.downloadedBytes > 0;
  const pct = () => modelPercent(props.item);

  const subtitle = () => {
    const item = props.item;
    const sizeTag = shortModelSizeTag(item.specLabel);
    if (item.status === "downloading") {
      const speed =
        item.speedBps > 0
          ? ` · ${(item.speedBps / (1024 * 1024)).toFixed(1)} MB/s`
          : "";
      return `${pct()}% · ${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)}${speed}`;
    }
    if (item.status === "ready") {
      const loading = item.isActive && item.isLoading ? " · 読み込み中…" : "";
      return `${sizeTag} · ${formatBytes(item.totalBytes)}${loading}`;
    }
    if (item.downloadedBytes > 0) {
      const label = item.status === "error" ? "中断" : "一時停止";
      return `${label} · ${formatBytes(item.downloadedBytes)} / ${formatBytes(item.totalBytes)}`;
    }
    return `${sizeTag} · 約 ${formatBytes(item.totalBytes)}`;
  };

  return (
    <>
      <Show when={props.showDivider}>
        <RowDivider />
      </Show>
      <div
        class={css({
          padding: "12px 16px",
          display: "flex",
          flexDirection: "column",
          gap: "8px",
        })}
      >
        <div
          class={css({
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
              gap: "2px",
              minWidth: 0,
            })}
          >
            <span
              class={css({
                fontSize: "13px",
                fontWeight: "500",
                color: "fg.primary",
              })}
            >
              {props.item.name}
            </span>
            <span
              class={css({
                fontSize: "11.5px",
                color: "fg.subtle",
                fontVariantNumeric: "tabular-nums",
              })}
            >
              {subtitle()}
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
            <Show when={isDownloading()}>
              <Button
                onClick={props.onCancel}
                class={buttonRecipe({ variant: "tonal" })}
              >
                キャンセル
              </Button>
            </Show>

            <Show when={props.item.status === "ready" && props.item.isActive}>
              <span class={statusBadgeRecipe({ tone: "primary" })}>
                使用中
              </span>
            </Show>

            <Show when={props.item.status === "ready" && !props.item.isActive}>
              <Show
                when={props.isConfirmingDelete}
                fallback={
                  <>
                    <Show when={props.item.canDelete}>
                      <Button
                        disabled={props.isBusy}
                        onClick={props.onRequestDelete}
                        class={buttonRecipe({ variant: "ghost" })}
                      >
                        削除
                      </Button>
                    </Show>
                    <Button
                      disabled={props.isBusy}
                      onClick={props.onActivate}
                      class={buttonRecipe({ variant: "tonal" })}
                    >
                      使う
                    </Button>
                  </>
                }
              >
                <Button
                  onClick={props.onCancelDelete}
                  class={buttonRecipe({ variant: "ghost" })}
                >
                  キャンセル
                </Button>
                <Button
                  disabled={props.isBusy}
                  onClick={() => props.onConfirmDelete(false)}
                  class={buttonRecipe({ variant: "danger" })}
                >
                  削除
                </Button>
              </Show>
            </Show>

            <Show when={!isDownloading() && props.item.status !== "ready"}>
              <Show when={hasPartial() && props.item.canDelete}>
                <Button
                  disabled={props.isBusy}
                  onClick={() => props.onConfirmDelete(true)}
                  class={buttonRecipe({ variant: "ghost" })}
                >
                  破棄
                </Button>
              </Show>
              <Button
                disabled={props.isBusy}
                onClick={props.onDownload}
                class={buttonRecipe({
                  variant: props.item.isActive ? "primary" : "tonal",
                })}
              >
                {hasPartial() || props.item.status === "error"
                  ? "再開"
                  : "ダウンロード"}
              </Button>
            </Show>
          </div>
        </div>

        <Show when={isDownloading() || hasPartial()}>
          <Progress
            value={pct()}
            max={100}
            aria-label={`${props.item.name}のダウンロード進捗`}
          >
            <ProgressTrack
              class={css({
                width: "100%",
                height: "3px",
                borderRadius: "pill",
                bg: "surface.control",
                overflow: "hidden",
              })}
            >
              <ProgressIndicator
                class={css({
                  height: "100%",
                  borderRadius: "pill",
                  transition: "width 140ms linear",
                })}
                style={{
                  "background-color":
                    props.item.status === "error"
                      ? token("colors.accent.error")
                      : isDownloading()
                        ? token("colors.accent.primary")
                        : token("colors.surface.trackIdle"),
                }}
              />
            </ProgressTrack>
          </Progress>
        </Show>

        <Show when={props.item.errorMessage}>
          <div
            role="alert"
            class={css({
              padding: "7px 10px",
              borderRadius: "8px",
              bg: "accent.errorSoft",
              color: "accent.error",
              fontSize: "11.5px",
              lineHeight: "1.45",
              wordBreak: "break-word",
            })}
          >
            {props.item.errorMessage}
          </div>
        </Show>
      </div>
    </>
  );
}
