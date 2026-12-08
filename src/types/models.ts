export type ModelKind = "asr" | "llm";

export type ModelItemStatus =
  | "not_downloaded"
  | "downloading"
  | "ready"
  | "error";

export interface ModelCatalogItem {
  id: string;
  kind: ModelKind;
  modelKey: string;
  name: string;
  specLabel: string;
  description: string;
  repo: string;
  status: ModelItemStatus;
  downloadedBytes: number;
  totalBytes: number;
  speedBps: number;
  errorMessage: string | null;
  isActive: boolean;
  isLoading: boolean;
  isLoaded: boolean;
  canDelete: boolean;
}

export interface SetupState {
  needsDownload: boolean;
  hasActiveDownloads: boolean;
  models: ModelCatalogItem[];
  totalDiskBytes: number;
  modelsDir: string;
}

export const INITIAL_SETUP_STATE: SetupState = {
  needsDownload: false,
  hasActiveDownloads: false,
  models: [],
  totalDiskBytes: 0,
  modelsDir: "",
};
