#!/bin/bash -l
# Template (do not submit until the owner approves): build the attempt-4 venv and the pinned model cache on a
# Nexus compute node, never on the submission node. Network is used here only, never inside a training job.
#   sbatch --export=ALL,COMMIT=<sha>,PYTHON_MODULE=<module providing python 3.12> scripts/rl4_launch/nexus_env.sbatch
#SBATCH --job-name=rl4-env
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/nexus-scratch/diyapr/leaguetst/rl4/logs/%x-%j.out
set -euo pipefail
: "${COMMIT:?set COMMIT}"
RL4=/fs/nexus-scratch/diyapr/leaguetst/rl4
CODE=$RL4/code/$COMMIT
if [ -n "${PYTHON_MODULE:-}" ]; then module load "$PYTHON_MODULE"; fi
mkdir -p "$RL4/logs" "$RL4/hf" "$RL4/env"
python3.12 -m venv "$RL4/venv"
source "$RL4/venv/bin/activate"
pip install --upgrade pip
pip install -r "$CODE/requirements-rl4-gpu.txt"
export HF_HOME=$RL4/hf
python - <<'EOF'
from huggingface_hub import snapshot_download
from leaguetst.rl4.llm.models import MODELS
for key in ("qwen3-8b", "qwen2.5-7b", "qwen2.5-1.5b"):
    spec = MODELS[key]
    path = snapshot_download(spec.hf_id, revision=spec.revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "tokenizer*"])
    print(key, spec.revision, path)
EOF
python - > "$RL4/env/VERSIONS.txt" <<'EOF'
import torch, transformers, peft, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "peft", peft.__version__, "vllm", vllm.__version__)
EOF
cat "$RL4/env/VERSIONS.txt"
