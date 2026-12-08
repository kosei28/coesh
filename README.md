# Koe

macOS 向けのプッシュトゥトーク音声入力 & AI テキスト編集アプリ（**ランタイム完全組み込み**・メニューバー常駐・フローティング HUD）。

外部の Python や Ollama は不要で、初回起動時に確認ダイアログからモデルをダウンロードするだけでローカル完結で動作します。

## 主な機能

- **ランタイム完全組み込み + 初回公式モデルダウンロード確認**
  - **ASR**: `candle`（純 Rust + Apple Silicon Metal GPU）組み込みで公式 **Cohere Transcribe 2 Nano (`CohereLabs/cohere-transcribe-2.0-nano`, 約 872 MB)** をプロセス内実行。
  - **LLM**: `llama-cpp-2`（Apple Silicon Metal GPU）組み込みで Google 公式 **Gemma 4 E4B QAT (`google/gemma-4-E4B-it-qat-q4_0-gguf`, 約 4.80 GB)** をプロセス内実行。
  - 初回起動時に確認ウィンドウが表示され、承認後に進捗表示・レジューム対応で `~/Library/Application Support/com.koe.app/models/` へ保存します。ダウンロード完了後は完全オフラインで動作します。
- **プッシュトゥトーク音声入力（デフォルト: Right ⌥ Option）**
  - macOS `CGEventTap` により右 Option を押している間だけ録音・認識し、離すと確定してアクティブな入力欄へ挿入します。
- **Cohere 内部仕様準拠のリアルタイム表示 & 35 秒エネルギー谷分割**
  - 発話中は 0.85 秒ごとに現在の発話全体を再認識してリアルタイム表示し、息継ぎや考え込みによる途中区切りを行いません。
  - 35 秒を超える長文のみ、Cohere ASR の内部チャンク分割と同じ「末尾 5 秒の最静寂ポイント（100ms ウィンドウ）」でチェックポイント確定します。
- **選択テキストの音声指示 AI 編集（Edit Mode）**
  - 入力欄でテキストを選択した状態で右 Option を押すと、発話内容を編集指示として **Gemma 4 E4B** へ渡し、ストリーミングプレビューしながら選択テキストを置換します。
- **差し替え可能なプロバイダ設計**
  - `config.json` から ASR（`embedded_cohere_nano` / `openai_compatible`）、LLM（`embedded_llama_cpp` / `ollama` / `openai_compatible` / `anthropic`）、ショートカット、言語（`asr.language`）を変更できます。

## 技術スタック

- **Backend**: Rust (Edition 2024), Tauri v2, `ort` (ONNX Runtime), `llama-cpp-2` (Metal), `rustfft`, `tokenizers`, `cpal`, `objc2` / `objc2-app-kit`
- **Frontend**: Solid 2 (`solid-js` 2.x + `@solidjs/web` 2.x), `@ui-sdk/solid` + `@ui-sdk/core`, Panda CSS (`@pandacss/dev` + `@pandacss/vite`), Vite 8, TypeScript 7

## 開発起動

```bash
pnpm install
pnpm tauri:dev
```

初回起動時は以下が表示されます：
1. **ローカルモデルのダウンロード確認画面**（「ダウンロードして開始」で Cohere Transcribe 2 Nano と Gemma 4 E4B を取得）
2. macOS の **プライバシーとセキュリティ** で「アクセシビリティ」「入力監視」「マイク」を許可

メニューバーの Koe アイコン → `Models / Download...` からいつでもモデル状態の確認・ダウンロードを開けます。
