#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "用法: $0 <音色名> <输入音频或视频路径> <参考文本>"
  echo "示例: $0 my_voice ~/Desktop/sample.mp4 \"大家好，今天我们来聊聊黑洞。\""
  exit 1
fi

VOICE_NAME="$1"
SRC_FILE="$2"
REF_TEXT="$3"

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VOICE_DIR="$PROJECT_DIR/voices/$VOICE_NAME"
mkdir -p "$VOICE_DIR"

ffmpeg -y -hide_banner -loglevel error \
  -i "$SRC_FILE" \
  -vn -ac 1 -ar 24000 -c:a pcm_s16le \
  -af "loudnorm=I=-16:TP=-1.5:LRA=11" \
  "$VOICE_DIR/ref.wav"

printf "%s\n" "$REF_TEXT" > "$VOICE_DIR/ref.txt"
echo "已生成克隆音色: $VOICE_DIR/ref.wav"
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$VOICE_DIR/ref.wav" | awk '{printf "音频时长: %.2f 秒\n", $1}'
