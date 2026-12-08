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
import {
  Progress,
  ProgressIndicator,
  ProgressTrack,
} from "@ui-sdk/solid/progress";
import { Show } from "solid-js";
import { css, cva } from "../../../styled-system/css";
import { token } from "../../../styled-system/tokens";
import {
  formatBytes,
  modelPercent,
  shortModelSizeTag,
} from "../../lib/format.ts";
import type { ModelCatalogItem } from "../../types/index.ts";
import { CheckIcon, DownloadIcon, TrashIcon } from "./icons.tsx";
import {
  buttonRecipe,
  RowDivider,
  statusBadgeRecipe,
} from "./primitives.tsx";

export const modelOriginBadgeRecipe = cva({
  base: {
    display: "inline-flex",
    alignItems: "center",
    fontSize: "10.5px",
    fontWeight: "500",
    lineHeight: "1",
    padding: "3px 7px",
    borderRadius: "pill",
    borderWidth: "1px",
    borderStyle: "solid",
    whiteSpace: "nowrap",
    flexShrink: 0,
  },
  variants: {
    origin: {
      local: {
        bg: "surface.control",
        borderColor: "transparent",
        color: "fg.muted",
      },
      external: {
        bg: "transparent",
        borderColor: "surface.cardBorder",
        color: "fg.muted",
      },
    },
  },
});

interface ModelRowProps {
  item: ModelCatalogItem;
  showDivider: boolean;
  isBusy: boolean;
  onDownload: () => Promise<void>;
  onCancel: () => Promise<void>;
  onDelete: (isPartial: boolean) => Promise<void>;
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
          padding: "13px 16px",
          display: "flex",
          flexDirection: "column",
          gap: "10px",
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
              <span class={modelOriginBadgeRecipe({ origin: "local" })}>
                ローカル
              </span>
            </div>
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
                class={buttonRecipe({ variant: "tonal", size: "sm" })}
              >
                キャンセル
              </Button>
            </Show>

            <Show when={props.item.status === "ready" && props.item.isActive}>
              <span class={statusBadgeRecipe({ tone: "primary" })}>
                <CheckIcon size={11} />
                <span>使用中</span>
              </span>
            </Show>

            <Show when={props.item.status === "ready" && !props.item.isActive}>
              <span
                class={css({
                  fontSize: "11.5px",
                  color: "fg.subtle",
                  padding: "0 4px",
                })}
              >
                ダウンロード済み
              </span>
              <Show when={props.item.canDelete}>
                <AlertDialog
                  onOpenChange={(open, details) => {
                    if (!open && details.returnValue === "confirm") {
                      void props.onDelete(false);
                    }
                  }}
                >
                  <AlertDialogTrigger
                    disabled={props.isBusy}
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
                        モデルを削除しますか？
                      </AlertDialogTitle>
                      <AlertDialogDescription
                        class={css({
                          fontSize: "12px",
                          lineHeight: "1.55",
                          color: "fg.muted",
                          margin: 0,
                        })}
                      >
                        {props.item.name}（{formatBytes(props.item.totalBytes)}
                        ）をローカルから削除します。必要になればいつでも再ダウンロードできます。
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
              </Show>
            </Show>

            <Show when={!isDownloading() && props.item.status !== "ready"}>
              <Show when={hasPartial() && props.item.canDelete}>
                <Button
                  disabled={props.isBusy}
                  onClick={() => props.onDelete(true)}
                  class={buttonRecipe({ variant: "ghost", size: "sm" })}
                >
                  破棄
                </Button>
              </Show>
              <Button
                disabled={props.isBusy}
                onClick={props.onDownload}
                class={buttonRecipe({
                  variant: props.item.isActive ? "primary" : "tonal",
                  size: "sm",
                })}
              >
                <DownloadIcon size={12} />
                <span>
                  {hasPartial() || props.item.status === "error"
                    ? "再開"
                    : "ダウンロード"}
                </span>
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
              padding: "8px 11px",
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
