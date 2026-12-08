import type { ModelCatalogItem } from "../types/index.ts";

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
  }
  return `${Math.round(bytes / 1024)} KB`;
}

export function modelPercent(item: ModelCatalogItem): number {
  if (item.status === "ready") return 100;
  if (item.totalBytes <= 0) return 0;
  return Math.min(
    100,
    Math.round((item.downloadedBytes / item.totalBytes) * 100),
  );
}

export function shortModelSizeTag(specLabel: string): string {
  return specLabel.split(" · ")[0] ?? specLabel;
}
