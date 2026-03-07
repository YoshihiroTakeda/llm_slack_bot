# kototoi Slack bot

**Kototoi** は、天文学研究者を支援するlocal LLM Slackボットです。arXivを中心とした学術論文とのやり取り、国旗リアクションによる多言語翻訳、チャンネルやDMでの会話型AIサポート、自動論文要約などの機能を提供します。Socket Mode で動作するため。local LLM環境を外部に公開することなく、安全にSlackワークスペース内で利用できます。

## 主な機能

### 1) リアクションによる翻訳（`reaction_added`）

メッセージに国旗リアクションを追加すると、その対応する言語に翻訳を行います。原理上LLMが対応している全ての言語について翻訳できますが、現在リアクションの購読を行なっているのは以下の言語のみです。LLMに適当に決めさせたので、今後updateする可能性があります。

**対応言語:**
```
"jp": "Japanese",
"us": "English",
"gb": "English",
"fr": "French",
"de": "German",
"es": "Spanish",
"it": "Italian",
"kr": "Korean",
"cn": "Chinese (Simplified)",
"tw": "Chinese (Traditional)",
"ru": "Russian"
```

**技術詳細:**
- `:flag-jp:` のような国旗リアクションを検出します（`flag-xx` / `xx` の両方に対応）。
- リアクションが付いた *そのメッセージ* 本文を取得して翻訳します（スレッド先頭ではありません）。
- 翻訳結果は、対象メッセージのスレッドに返信します。
- コード内では `FLAG_TO_LANG` で定義されています（必要に応じて拡張してください）。

### 2) channelでのメンションによる会話（`app_mention`）

channelに招待すると @kototoi をつけたメッセージに対して返信してきます。

**技術詳細:**
- チャンネル等で bot がメンションされたメッセージを処理します。
- メッセージ内に arXiv URL があれば arXiv API からメタデータを取得し、LLM への入力に含めます。
- 追加指示がない（空/リンクのみ）場合は、既定プロンプト（論文サマリ形式）を補います。

### 3) DMでの会話（IM の `message`）

kototoiはDMでの会話が可能です。threadを作成するとそのthread内の会話内容を参照して応答します。

**技術詳細:**
- DM（`channel_type == im`）のみを処理します。
- bot 自身の投稿は無視してループを防止します。
- DM のスレッド返信では、スレッド全体を取得して「会話コンテキスト」として LLM に渡し、同じスレッドに返信します。

### 4) 特定channelに対しての自動応答

特定のchannelについてはメンションをつけなくても条件を満たした時に特定の返信を返すことができます。
- 条件設定および返信内容に関しては管理者が設定する必要があります。
- 例: arxiv linkのみを貼った場合に、その内容のまとめを送信する

## arXiv 連携

- arXiv URL（`abs` / `pdf`）から arXiv ID を抽出します。
- `https://export.arxiv.org/api/query?id_list=...` を叩いてタイトル/著者/要旨を取得します。
- 取得結果はメモリにキャッシュします（TTL: 6 時間）。
- LLM には *与えられた要旨で根拠づけられる範囲内でのみ* 回答し、不足情報は不足と明示するよう指示します。

## Ollama 連携

- `langchain_ollama.ChatOllama` を `create_agent(...)` 経由で利用します。
- `OLLAMA_MODEL` を使用し、tool calling（`web_search` / `arxiv_rag_answer`）を維持したまま `astream(...)` で応答を逐次生成します。
- Slack への返信は `chat_stream` / `chat.startStream` 系を優先し、利用できない場合は同一メッセージの逐次更新にフォールバックします。

翻訳は `translate_with_ollama()`、通常の応答は `ask_ollama()` が担当します。

## 環境変数

必須:

- `SLACK_BOT_TOKEN`: Bot User OAuth Token（`xoxb-...`）
- `SLACK_APP_TOKEN`: Socket Mode 用 App-Level Token（`xapp-...`）

任意:

- `OLLAMA_BASE_URL`（デフォルト: `http://ollama:11434`）
- `OLLAMA_MODEL`（デフォルト: `gpt-oss:20b`）
- `OLLAMA_TRANSLATION_MODEL`（デフォルト: `OLLAMA_MODEL`。翻訳専用に軽量・非thinkingモデルを推奨）

## 推奨 Slack 権限（目安）

正確なスコープはワークスペース構成に依存しますが、`app.py` を前提にすると概ね以下が必要です。

- Events
  - `reaction_added`
  - `app_mention`
  - `message.im`（DM）
- Web API（参照/投稿）
  - `chat:write`
  - `channels:history` / `groups:history` / `im:history` / `mpim:history`（利用場所に応じて）
  - `reactions:read`

### Slack app manifest（例）

Slack App をセットアップする際の出発点として、以下の manifest を利用できます。

```json
{
  "display_information": {
    "name": "kototoi"
  },
  "settings": {
    "org_deploy_enabled": false,
    "socket_mode_enabled": true,
    "is_hosted": false,
    "token_rotation_enabled": false,
    "event_subscriptions": {
      "bot_events": [
        "app_mention",
        "message.channels",
        "message.im"
      ]
    }
  },
  "oauth_config": {
    "scopes": {
      "bot": [
        "app_mentions:read",
        "chat:write",
        "im:history",
        "files:read",
        "channels:history",
        "groups:history",
        "reactions:read"
      ]
    }
  },
  "features": {
    "bot_user": {
      "display_name": "kototoi",
      "always_online": true
    }
  }
}
```

また、アプリ設定の「App-Level Tokens」で App-Level Token を発行しておく必要がある場合があります。
Socket Mode では `connections:write` スコープ付きのトークンが必要です。

## プロジェクト構造

```
slack_bot/
├── app.py                    # メインエントリポイント
├── src/
│   ├── config.py            # 設定と定数
│   ├── handlers/            # イベントハンドラー
│   │   ├── arxiv_handler.py    # arXiv API 連携
│   │   ├── image_handler.py    # ビジョンモデル用画像処理
│   │   └── llm_handler.py      # LLM/Ollama 対話
│   ├── utils/               # ユーティリティモジュール
│   │   ├── message_utils.py    # メッセージ処理ユーティリティ
│   │   ├── thread_utils.py     # スレッドコンテキスト管理
│   │   └── prompt_builder.py   # LLM プロンプト構築
│   └── core/                # コアツール
│       └── tools.py            # ウェブ検索と arXiv RAG ツール
├── test/                    # テストスイート
└── requirements.txt         # 依存関係
```

## 実行方法

この bot は Socket Mode で起動します。

- エントリポイント: `python app.py`
- `__main__` で `SocketModeHandler(app, SLACK_APP_TOKEN).start()` を呼びます

Docker 運用の場合は `Dockerfile` と `requirements.txt` を参照してください。

root-less Docker コンテナを使う場合、ログアウト時に systemd サービスが終了しないよう注意してください。
ユーザーの lingering は次のコマンドで有効化できます:

```
loginctl enable-linger <USER>

loginctl show-user <USER> -p Linger
# Linger=yes なら lingering は有効です。
```

## テストの実行

Docker Compose でテストを実行します:

```bash
docker-compose -f docker-compose.test.yml run --rm slack-bot-test
```

## 内部関数の概要

- `strip_mentions(text)`: Slack メンション（`<@U...>`）を除去
- `translate_with_ollama(text, target_language)`: テキストを目標言語に翻訳
- `fetch_message_text(client, channel, ts)`: `ts` マッチで正確なメッセージ本文を取得
- `fetch_thread_messages(client, channel, thread_ts, limit=60)`: スレッド全体を時系列順に取得
- `build_thread_context(messages, bot_user_id=None)`: スレッドメッセージを LLM 用にフォーマット。長いスレッド（4件以上）は圧縮してコンテキスト窓に収まるよう調整
- `extract_arxiv_ids(text)` / `fetch_arxiv_meta(arxiv_id)` / `build_arxiv_context(user_text, add_abstract=False, max_papers=2)`: arXiv ID 抽出、メタデータ取得（TTL 6時間でメモリキャッシュ）、コンテキストフォーマット
- `apply_default_user_message(text)`: 空/リンクのみの場合、既定メッセージ（「こんにちは」または arXiv サマリ指示）を適用
- `build_llm_prompt_parts(system_preamble, user_message, arxiv_ctx="", thread_ctx="", has_images=False)`: システムプロンプトとユーザープロンプト部分を構築
- `ask_ollama(system_prompt, user_prompt=None, images=None)`: ストリーム応答を集約して最終テキストを返す互換ラッパー
- `ask_ollama_stream(system_prompt, user_prompt=None, images=None)`: tool calling 対応の LangChain agent を `astream(...)` で逐次実行
- `prepare_image_payload(messages)` / `message_has_image_files(event)`: ビジョンモデル用に画像データ URL を抽出・準備

