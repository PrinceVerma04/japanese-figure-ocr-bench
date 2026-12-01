#!/usr/bin/env bash
# Create the four virtual environments used by the benchmark (Linux, NVIDIA GPU, driver supporting CUDA 12.9+/13.x).
#   scripts/setup_envs.sh            # all
#   scripts/setup_envs.sh vllm hf    # subset
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv python install 3.12
for e in ${@:-hf ndl paddle vllm}; do
  uv venv -q -p 3.12 "envs/venv-$e"
  case $e in
    vllm)   uv pip install -p "envs/venv-$e/bin/python" --torch-backend=auto -r "requirements/venv-$e.txt" ;;
    paddle) uv pip install -p "envs/venv-$e/bin/python" -r "requirements/venv-$e.txt" \
              --index-url https://pypi.org/simple \
              --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ --index-strategy unsafe-best-match ;;
    *)      uv pip install -p "envs/venv-$e/bin/python" -r "requirements/venv-$e.txt" ;;
  esac
  echo "ready: envs/venv-$e"
done
