#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac. Run from the project folder: bash setup_mac.sh
# Uses your existing Python and Ollama model; downloads only what is missing.
set -e
command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download"; exit 1; }
PY=${PY:-python3}
$PY -m pip install alfworld sentence-transformers openai pyyaml numpy matplotlib
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/alfworld_data}"
if [ -d "$ALFWORLD_DATA/json_2.1.1" ]; then echo "ALFWorld data found in $ALFWORLD_DATA"; else alfworld-download; fi
[ -f base_config.yaml ] || curl -L -o base_config.yaml https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml
ollama list | grep -q "llama3.1:8b" || ollama pull llama3.1:8b
ollama create llama8b-8k -f Modelfile
$PY tests/test_offline.py
echo
echo "Done. In each new terminal: export ALFWORLD_DATA=$ALFWORLD_DATA"
