"""独自例外（詳細設計書 §6）。素の Exception は投げない。"""


class SingcoachError(Exception):
    """本システムの例外の基底。CLI はこれを捕捉して日本語メッセージを出す。"""


class AudioLoadError(SingcoachError):
    """音声ファイルの読み込みに失敗した（ffmpeg 未導入の可能性を含む）。"""


class NoStableNotesError(SingcoachError):
    """音域テストで安定して伸ばした音が見つからなかった。"""


class SchemaValidationError(SingcoachError):
    """出力 JSON が定義済みスキーマに一致しなかった（内部エラー）。"""


class LLMUnavailableError(SingcoachError):
    """LLM API の呼び出しに失敗した（フェーズ2以降）。"""


class SeparationError(SingcoachError):
    """音源分離に失敗した（demucs 未導入・モデル読み込み失敗など）。"""
