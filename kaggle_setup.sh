#!/usr/bin/env bash
# Kaggle (GPU T4 x2, Internet ON). Installs Ollama + ALFWorld and starts one Ollama server per GPU.
set -e
cd /kaggle/working/rbank_project
pip install -q alfworld sentence-transformers openai pyyaml
export ALFWORLD_DATA=/kaggle/working/alfworld_data
[ -d "$ALFWORLD_DATA/json_2.1.1" ] || alfworld-download
[ -f base_config.yaml ] || curl -sL -o base_config.yaml https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml
command -v zstd >/dev/null || apt-get -qq install -y zstd >/dev/null
command -v ollama >/dev/null || (curl -fsSL https://ollama.com/install.sh | sh)
# one server per GPU: GPU0 -> port 11434, GPU1 -> port 11435
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve > ollama0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 nohup ollama serve > ollama1.log 2>&1 &
sleep 8
OLLAMA_HOST=127.0.0.1:11434 ollama pull llama3.1:8b
OLLAMA_HOST=127.0.0.1:11434 ollama create llama8b-8k -f Modelfile
python tests/test_offline.py
echo "SETUP DONE"
