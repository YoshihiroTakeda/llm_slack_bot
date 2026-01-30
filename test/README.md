# Unit Tests for Slack Bot

テストスイートの概要と実行方法です。

## テスト構成

### ディレクトリ構造
```
slack_bot/
├── test/
│   ├── __init__.py
│   ├── conftest.py                 # pytest fixtures
│   ├── test_config.py              # Config module tests
│   ├── test_message_utils.py       # Message utilities tests
│   ├── test_arxiv_handler.py       # arXiv handler tests
│   ├── test_thread_utils.py        # Thread context tests
│   ├── test_image_handler.py       # Image processing tests
│   ├── test_prompt_builder.py      # Prompt building tests
│   ├── test_tools.py               # Tools module tests
│   └── test_app.py                 # App event handlers tests
└── pytest.ini                      # Pytest configuration
```

## インストール

テスト実行に必要なパッケージをインストール:

```bash
pip install pytest pytest-cov pytest-mock
```

## テスト実行

### すべてのテストを実行
```bash
pytest
```

### 特定のテストモジュールを実行
```bash
pytest test/test_config.py
pytest test/test_message_utils.py
```

### 特定のテストクラスを実行
```bash
pytest test/test_config.py::TestFlagMapping
```

### 特定のテストを実行
```bash
pytest test/test_config.py::TestFlagMapping::test_flag_to_lang_contains_common_languages
```

### 詳細出力付きで実行
```bash
pytest -v
```

### カバレッジレポート付きで実行
```bash
pytest --cov=. --cov-report=html
```

### 並行実行（高速化）
```bash
pip install pytest-xdist
pytest -n auto
```

## テストファイルの説明

### [test_config.py](test/test_config.py)
- **FlagMapping**: 言語フラグマッピングのテスト
- **FlagRegex**: フラグ正規表現パターンのテスト
- **ArxivIdRegex**: arXiv ID 抽出の正規表現テスト
- **Constants**: 設定定数のバリデーション

### [test_message_utils.py](test/test_message_utils.py)
- **StripMentions**: Slack メンション削除のテスト
- **ApplyDefaultUserMessage**: デフォルトメッセージ適用のテスト
- **IsBotEvent**: ボットイベント検出のテスト
- **FetchMessageText**: メッセージ取得のテスト
- **FetchThreadMessages**: スレッドメッセージ取得のテスト
- **TranslateWithOllama**: Ollama による翻訳のテスト

### [test_arxiv_handler.py](test/test_arxiv_handler.py)
- **ExtractArxivIds**: arXiv ID 抽出のテスト
- **IsOnlyArxivLinks**: arXiv のみのテキスト判定テスト
- **FetchArxivMeta**: arXiv メタデータ取得のテスト（キャッシング含む）
- **BuildArxivContext**: arXiv コンテキスト構築のテスト

### [test_thread_utils.py](test/test_thread_utils.py)
- **BuildThreadContext**: スレッドコンテキスト構築のテスト
- 短いスレッド、長いスレッド（圧縮）、メンション削除などをカバー

### [test_image_handler.py](test/test_image_handler.py)
- **IsVisionModel**: Vision モデル検出のテスト（キャッシング含む）
- **ExtractImageUrls**: メッセージから画像 URL 抽出のテスト
- **MessageHasImageFiles**: 画像ファイル検出のテスト

### [test_prompt_builder.py](test/test_prompt_builder.py)
- **BuildLlmPromptParts**: LLM プロンプト構築のテスト
- システム/ユーザープロンプト生成、コンテキスト統合

### [test_tools.py](test/test_tools.py)
- **ResolveArxivId**: arXiv ID 解決のテスト
- **HtmlToTextLlmFriendly**: HTML to LLM-friendly テキスト変換のテスト
- **FetchArxivHtml**: HTML 取得のテスト
- **HtmlToText**: HTML パース＆メタデータ抽出のテスト
- **ArxivIdRegex**: 正規表現パターン検証

### [test_app.py](test/test_app.py)
- **IsTargetArxivSummaryChannel**: チャンネルフィルタリングのテスト
- **ShouldAutoSummarizeArxivMessage**: 自動要約判定のテスト
- **ReactionAddedHandler**: リアクション翻訳ハンドラのテスト
- **AppMentionHandler**: メンションハンドラのテスト
- **MessageHandler**: メッセージルーティングのテスト
- **DmMessageHandler**: DM メッセージ処理のテスト
- **ChannelMessageHandler**: チャンネルメッセージ処理のテスト

## Fixtures (conftest.py)

共通 fixtures:
- `mock_slack_client`: Mock Slack クライアント
- `sample_message`: サンプル Slack メッセージ
- `sample_thread_messages`: サンプルスレッドメッセージ
- `sample_arxiv_metadata`: サンプル arXiv メタデータ
- `sample_message_with_image`: 画像付きメッセージ

## カバレッジ目標

- 現在のテストカバレッジ: **全モジュール** に対する基本的なユニットテスト
- 目標: 80%+ のコードカバレッジ

## Mock / Patch 戦略

- 外部 API 呼び出し（Ollama、arXiv、Slack）は `@patch` でモック
- データベース操作もモック
- ネットワーク通信をシミュレート

## CI/CD 統合

GitHub Actions などで自動実行する場合:

```yaml
- name: Run tests
  run: pytest --cov=. --cov-report=xml
  
- name: Upload coverage
  uses: codecov/codecov-action@v3
```

## デバッグ

特定のテストをデバッグモードで実行:

```bash
pytest test/test_config.py::TestFlagMapping -vv --pdb
```

## トラブルシューティング

### Import エラーが発生する場合
`conftest.py` の path insertion を確認してください。

### モック関連のエラー
`unittest.mock` が正しくインポートされているか確認してください。

### 環境変数関連のエラー
テスト実行前に必要な環境変数を設定してください。

## 今後の改善

- [ ] Integration tests の追加（実際の Slack API との統合テスト）
- [ ] E2E テストの追加
- [ ] パフォーマンステストの追加
- [ ] 負荷テストの追加
- [ ] より詳細なエラーケースのカバレッジ
