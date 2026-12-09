# coesh

Apple Silicon macOS 向けの Push-to-Talk 音声入力 & LLM テキスト編集アプリ（**純 Rust + Apple Metal 4.0 ランタイム完全組み込み**・メニューバー常駐・フローティング HUD）。

外部の Python や推論サーバーは不要で、初回起動時にモデルをダウンロードするだけでローカル完結・オフラインで動作します。必要に応じて複数の OpenAI 互換 API モデルを登録し、用途ごとに使い分けることもできます。

## 主な機能

- **純 Rust + Apple Metal 4.0 ネイティブ推論（完全組み込み）**
  - **ASR**: Apple Silicon 向け自作 Metal 4.0 コンピュートカーネルにより、公式 **Cohere Transcribe 2 (`2B`, 高精度)** および **Cohere Transcribe 2 Nano (`450M`, 推奨)** の `safetensors` を初回ロード時に GPU 上で INT8 / Q4 ゼロコピー `mmap` キャッシュへ自動変換して実行します。
  - **LLM**: Apple Silicon 向け自作 Metal 4.0 推論エンジンにより、Google 公式 **Gemma 4 E4B QAT (`gemma-4-E4B_q4_0-it.gguf`)** をゼロコピー `mmap` で実行します。発話中の投機的 KV プリフィル（Longest Common Prefix 再利用）と、ロスレス Prompt Lookup デコーディングを備えています。
  - モデルのダウンロードはレジューム対応（`.part` ファイル保持）で `~/Library/Application Support/coesh/models/` に保存されます。
- **Push-to-Talk 音声入力 & Speech Horizon ストリーミング確定**
  - macOS `CGEventTap` により、Push-to-Talk キー（デフォルト: `右 ⌥ Option`）を押している間だけ録音・リアルタイム認識し、離すと確定テキストをアクティブな入力欄へ自動入力します。
  - デコーダのクロスアテンションから抽出したトークン単位タイムスタンプと LocalAgreement-2 により、環境雑音に左右されず自然な文・節の切れ目や発話終了で確定します。
  - テキスト入力は Accessibility API による直接読み書きを優先し、非対応アプリではクリップボード経由（履歴ツール除外マーカー付与・全タイプ復元対応）または直接 Unicode キー入力にフォールバックします。
- **LLM による音声入力の整形 & 選択テキストの音声編集**
  - **音声入力の整形**: 認識したテキストを LLM で整えてから入力します。
  - **テキスト編集**: テキストを選択した状態で話しかけると、前後コンテキストとともに選択テキストを書き換え、フローティング HUD にストリーミング表示します。`Return` で確定、`Esc` でキャンセル、再度 Push-to-Talk キーを押して追加の修正指示（マルチターン編集）を行えます。
  - 整形・編集それぞれ独立して ON/OFF、使用モデル、前後コンテキスト参照、Reasoning、思考トークン上限、Temperature、システムプロンプトを設定できます。両方オフにすれば LLM モデルなしでも動作します。
- **複数 OpenAI 互換 API モデルの登録 & 用途別選択**
  - **モデル**タブでローカルモデルのダウンロード・削除と、複数の OpenAI 互換 API モデル（OpenAI、Ollama、LM Studio など）の追加・編集・削除を一元管理できます。
  - 実際に使用するモデルは **一般**（音声認識）・**LLM**（整形 / テキスト編集）の各タブから個別に選択できます。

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
    ├── VoiceHud.tsx              # フローティング音声・テキスト編集 HUD
    ├── WaveformMeter.tsx         # リアルタイム音声波形メーター
    ├── SettingsWindow.tsx        # サイドバータブ付き設定ウィンドウ
    └── settings/                 # 設定タブ群（General / LLM / Models / Permissions）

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
├── orchestrator/                 # セッション制御・モデルプリロード・LLM 編集フロー
└── macos/                        # CGEventTap ホットキー・AX 読み書き・ペースト・自動起動・HUD 制御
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

1. **モデル**タブからローカルモデル（Cohere Transcribe 2 / Cohere Transcribe 2 Nano / Gemma 4 E4B）をダウンロード、または外部 API モデルを追加
2. macOS の **システム設定 → プライバシーとセキュリティ** で「アクセシビリティ」「入力監視」「マイク」を許可

設定ファイルは `~/Library/Application Support/coesh/config.json` に保存され、設定ウィンドウ下部の「config.json を開く」からいつでも開けます。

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
