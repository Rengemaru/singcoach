"""音声の入出力（録音・ファイル読み込み）。最下層で、上位を import しない。"""

from singcoach.io.audio import load, record

__all__ = ["load", "record"]
