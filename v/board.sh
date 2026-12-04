#!/usr/bin/env bash
# One audition entry on one machine: Kokoro sample clips first, then the engine it needs, then the takes, then the checks.
#   bash v/board.sh <entry>      (entries are in v/board.json)
set -uo pipefail
E=$1
python v/board.py refs "$E" || exit 1
case "$E" in
  nar_cb_*) pip install -q chatterbox-tts==0.1.7 || exit 1 ;;
  nar_qwen|cast|v3_gran_*|v3_off_qwen|v4_gran) pip install -q -U qwen-tts || exit 1 ;;
esac
pip list 2>/dev/null | grep -iE "^(chatterbox|qwen|torch |transformers|huggingface)" || true
python v/board.py gen "$E" || exit 1
if [ "$E" = cast ]; then { pip install -q chatterbox-tts==0.1.7 && python v/board.py gen cast_cb; } || echo "the Chatterbox copy of the cast failed; the Qwen takes still get checked"; fi
python v/board.py check "$E" || exit 1
if [ "$E" = cast ] && [ -d out/board/cast_cb/takes ]; then python v/board.py check cast_cb || echo "cast_cb check failed"; fi
exit 0
