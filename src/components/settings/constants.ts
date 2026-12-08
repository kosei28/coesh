import type { PermissionSection } from "../../types/index.ts";

/** All 14 languages supported by Cohere Transcribe 2, plus auto-detect. */
export const ASR_LANGUAGE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "auto", label: "自動検出" },
  { value: "ja", label: "日本語 (ja)" },
  { value: "en", label: "English — 英語 (en)" },
  { value: "zh", label: "中文 — 中国語 (zh)" },
  { value: "ko", label: "한국어 — 韓国語 (ko)" },
  { value: "de", label: "Deutsch — ドイツ語 (de)" },
  { value: "es", label: "Español — スペイン語 (es)" },
  { value: "fr", label: "Français — フランス語 (fr)" },
  { value: "it", label: "Italiano — イタリア語 (it)" },
  { value: "pt", label: "Português — ポルトガル語 (pt)" },
  { value: "nl", label: "Nederlands — オランダ語 (nl)" },
  { value: "pl", label: "Polski — ポーランド語 (pl)" },
  { value: "el", label: "Ελληνικά — ギリシャ語 (el)" },
  { value: "vi", label: "Tiếng Việt — ベトナム語 (vi)" },
  { value: "ar", label: "العربية — アラビア語 (ar)" },
];

export const BUDGET_PRESETS: Array<{ value: string; label: string }> = [
  { value: "128", label: "128" },
  { value: "256", label: "256" },
  { value: "512", label: "512" },
  { value: "0", label: "無制限" },
];

export const PERMISSION_ROWS: Array<{
  section: PermissionSection;
  title: string;
  description: string;
}> = [
  {
    section: "accessibility",
    title: "アクセシビリティ",
    description: "選択中テキストの読み取りと、結果の自動貼り付けに使用",
  },
  {
    section: "input_monitoring",
    title: "入力監視",
    description: "グローバルショートカット検知と、HUD 表示中のキー捕捉に使用",
  },
  {
    section: "microphone",
    title: "マイク",
    description: "音声入力の録音に使用",
  },
];
