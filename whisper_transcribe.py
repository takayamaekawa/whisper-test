#!/usr/bin/env python3
"""
動画・音声ファイルをWhisperで文字起こしするスクリプト

使い方:
    python whisper_transcribe.py /path/to/file.mov
    python whisper_transcribe.py /path/to/file.m4a
    python whisper_transcribe.py /path/to/file.wav

インストール:
    uv pip install faster-whisper
"""

import argparse
import os
import subprocess
import tempfile

from faster_whisper import WhisperModel


def check_has_audio(input_path: str) -> bool:
    """ファイルに音声ストリームが存在するか確認する。"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1", input_path],
        capture_output=True,
        text=True,
    )
    return "audio" in result.stdout


def extract_audio(input_path: str) -> str:
    """動画・音声から16kHz monoのWAVを一時ファイルに書き出す。"""
    if not check_has_audio(input_path):
        raise ValueError(
            f"音声ストリームが見つかりません: {input_path}\n"
            "画面収録の場合、録音時にマイクがオフになっていた可能性があります。"
        )
    tmp = tempfile.mktemp(suffix=".wav")
    subprocess.run(
        ["ffmpeg", "-i", input_path, "-ar", "16000", "-ac", "1", "-y", tmp],
        check=True,
        capture_output=True,
    )
    return tmp


def transcribe(audio_path: str, model_size: str = "large-v3") -> None:
    print(f"モデル読み込み中: {model_size}")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print("文字起こし中...")
    segments, info = model.transcribe(audio_path, language="ja")

    print(f"\n言語: {info.language}  確信度: {info.language_probability:.2f}\n")
    print("-" * 60)
    for seg in segments:
        print(f"[{seg.start:6.1f}s - {seg.end:6.1f}s]  {seg.text.strip()}")
    print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="動画・音声をWhisperで文字起こし")
    parser.add_argument("input", help="入力ファイル（mov / m4a / wav など）")
    parser.add_argument(
        "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisperモデルサイズ（デフォルト: large-v3）",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"エラー: ファイルが見つかりません: {args.input}")
        return

    ext = os.path.splitext(args.input)[1].lower()
    wav_extensions = {".wav"}

    if ext in wav_extensions:
        audio_path = args.input
        tmp_path = None
    else:
        print(f"音声を抽出中: {args.input}")
        audio_path = extract_audio(args.input)
        tmp_path = audio_path

    try:
        transcribe(audio_path, model_size=args.model)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    main()

