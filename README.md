# coesh

Apple Silicon macOS 向けのプッシュトゥトーク音声入力 & AI テキスト編集アプリ（**純 Rust + Apple Metal 4.0 ランタイム完全組み込み**・メニューバー常駐・フローティング HUD）。

外部の Python や推論サーバーは不要で、初回起動時にモデルをダウンロードするだけでローカル完結・オフラインで動作します。必要に応じて OpenAI 互換 API への切り替えにも対応しています。

## 主な機能

- **純 Rust + Apple Metal 4.0 ネイティブ推論（完全組み込み）**
  - **ASR**: Apple Silicon 向け自作 Metal 4.0 コンピュートカーネルにより、公式 **Cohere Transcribe 2 Nano (`450M`, 推奨)** および **Cohere Transcribe 2 (`2B`, 高精度)** の `safetensors` を初回ロード時に GPU 上で INT8 / Q4 ゼロコピー `mmap` キャッシュへ自動変換して実行します。
  - **LLM**: Apple Silicon 向け自作 Metal 4.0 推論エンジンにより、Google 公式 **Gemma 4 E4B QAT (`gemma-4-E4B_q4_0-it.gguf`)** をゼロコピー `mmap` で実行します。発話中の投機的 KV プリフィル（Longest Common Prefix 再利用）と、ロスレス Prompt Lookup デコーディングを備えています。
  - モデルのダウンロードはレジューム対応（`.part` ファイル保持）で `~/Library/Application Support/coesh/models/` に保存されます。
- **プッシュトゥトーク音声入力 & Speech Horizon ストリーミング確定**
  - macOS `CGEventTap` により、ホットキー（デフォルト: `Right ⌥ Option`）を押している間だけ録音・リアルタイム認識し、離すと確定テキストをアクティブな入力欄へ自動入力します。
  - デコーダのクロスアテンションから抽出したトークン単位タイムスタンプと LocalAgreement-2 により、環境雑音に左右されず自然な文・節の切れ目や発話終了で確定します。
  - オプションでローカル LLM によるリアルタイム整形（Dictation Polish）を有効にできます。
- **選択テキストの音声指示 AI 編集（Edit Mode）**
  - テキストを選択した状態でホットキーを押すと、前後コンテキストとともに選択テキストを LLM へ渡し、音声指示による書き換え結果をフローティング HUD にストリーミング表示します。
  - プレビュー確認後に `Return` で確定、`Esc` でキャンセル、再度ホットキーで追加の修正指示（マルチターン編集）を行えます。
- **OpenAI 互換 API 対応**
  - ASR・LLM それぞれ、組み込み Metal 4.0 ランタイムと OpenAI 互換 API（`/v1/audio/transcriptions`, `/v1/chat/completions`）を個別に切り替えられます。

## 技術スタック

- **Backend**: Rust (Edition 2024), Tauri v2, Apple Metal 4.0 (`objc2-metal`), `memmap2`, `safetensors`, `tokenizers`, `cpal`, `objc2` / `objc2-app-kit`, `parking_lot`, `reqwest`
- **Frontend**: Solid 2 (`solid-js` 2.x + `@solidjs/web` 2.x), `@ui-sdk/solid` + `@ui-sdk/core`, Panda CSS (`@pandacss/dev` + `@pandacss/vite`), Vite 8, TypeScript 7

## プロジェクト構成

```text
src/                              # Solid 2 + Panda CSS フロントエンド
├── App.tsx                       # ウィンドウ種別ごとのエントリ（overlay / settings）
├── types/                        # Tauri IPC 型定義（config / hud / models）
├── lib/                          # Tauri IPC クライアント・モック・ショートカット整形
└── components/
    ├── VoiceHud.tsx              # フローティング音声・AI 編集 HUD
    ├── WaveformMeter.tsx         # リアルタイム音声波形メーター
    ├── SettingsWindow.tsx        # サイドバータブ付き設定ウィンドウ
    └── settings/                 # 設定タブ群（General / AI / Models / Permissions）

src-tauri/src/                    # Rust + Metal 4.0 バックエンド
├── lib.rs                        # Tauri アプリ初期化・トレイ・コマンド登録
├── metal.rs                      # 共通 Apple Metal 4.0 デバイス・パイプライン・mmap ラッパー
├── config/                       # 設定スキーマ・ショートカット・デフォルトプロンプト
├── models/                       # モデルカタログ・ローカル配置・ダウンロード管理
├── audio/                        # マイク入力キャプチャ・リサンプリング・WAV エンコード
├── asr/
│   ├── cohere/                   # Cohere Transcribe 2 Metal 4.0 推論エンジン & カーネル
│   ├── streaming.rs              # Speech Horizon ストリーミング確定制御
│   └── openai_compat.rs          # OpenAI 互換 ASR クライアント
├── llm/
│   ├── gguf/                     # ゼロコピー GGUF v2/v3 パーサ & Gemma 4 BPE トークナイザ
│   ├── gemma4/                   # Gemma 4 E4B Metal 4.0 推論エンジン & 投機的プリフィル
│   └── openai_compat.rs          # OpenAI 互換 LLM ストリーミングクライアント
├── orchestrator/                 # セッション制御・モデルプリロード・AI 編集フロー
└── macos/                        # CGEventTap ホットキー・AX 選択取得・ペースト・HUD 制御
```

## 開発・テスト

### 必要環境

- Apple Silicon Mac（Metal 4.0 対応の macOS）
- Rust (Edition 2024 対応ツールチェイン)
- Node.js & `pnpm`

### 開発起動

```bash
pnpm install
pnpm tauri:dev
```

初回起動時は以下のセットアップが必要です：

1. **モデルタブ**から組み込みモデル（Cohere Transcribe 2 Nano / Gemma 4 E4B）をダウンロード
2. macOS の **システム設定 → プライバシーとセキュリティ** で「アクセシビリティ」「入力監視」「マイク」を許可

設定ファイルは `~/Library/Application Support/coesh/config.json` に保存され、メニューバーまたは設定ウィンドウからいつでも編集できます。

### ビルド・署名・インストール（`/Applications/coesh.app`）

```bash
pnpm install:app
```

ローカルの自己署名コード署名証明書（デフォルト: `coesh Dev`、未作成なら初回にログインキーチェーンへ自動作成）を使ってリリースビルド・署名・`/Applications/coesh.app` へのインストールをまとめて行います。固定証明書で署名されるため、再インストールしても macOS のアクセシビリティ・入力監視・マイク権限がリセットされません。

### 検証・テストコマンド

```bash
# フロントエンド型チェック & ビルド
pnpm typecheck
pnpm build

# Rust リント & ユニットテスト（モデル不要・高速実行）
cargo clippy --manifest-path src-tauri/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path src-tauri/Cargo.toml --lib

# 実 GPU・実モデル結合テスト & パフォーマンスベンチマーク（モデルダウンロード済み環境）
cargo test --manifest-path src-tauri/Cargo.toml --release --lib -- --ignored --nocapture
```

## ライセンス

[MIT License](LICENSE)
