#!/bin/bash
# Owner-run, once, on a Zaratan login node (network is used here only, never inside a job): stage the pinned 8B weights
# and build the vLLM environment under the LeagueTST scratch folder, which counts against the msai635 group's quota
# (about 26 GiB free on 8 Dec 2026). The 8B weights take about 16.4 GB and the vLLM environment about 8 GB, so there is
# no room for a packed copy of the environment or for the 7B fallback at the same time (the fallback is staged only
# after the 8B is removed, by the owner's dated decision).
#
#   bash scripts/rl4_launch/zaratan_stage.sh weights qwen3-8b   # HF cache + sha256 manifest, then read-only
#   bash scripts/rl4_launch/zaratan_stage.sh env                 # $RL4/env/venv-vllm from requirements-rl4-gpu.txt
set -euo pipefail
LEAGUETST=${LEAGUETST:-/scratch/zt1/project/msai635/user/diyapr/leaguetst}
RL4=$LEAGUETST/rl4
HF=$LEAGUETST/hf
CODE=${CODE:?set CODE to a read-only zrun code folder of the commit (.../leaguetst/code/<branch>-<sha12>)}
what=${1:?weights or env}

need_gb() {
    local free
    free=$(df -BG --output=avail "$LEAGUETST" | tail -1 | tr -dc 0-9)
    if [ "$free" -lt "$1" ]; then echo "only ${free} GB free under $LEAGUETST; $1 GB needed" >&2; exit 3; fi
}

case "$what" in
    weights)
        key=${2:?model key}
        need_gb 18
        mkdir -p "$HF"
        chmod -R u+w "$HF" 2>/dev/null || true
        PYTHONPATH="$CODE" python3 - "$key" "$HF" <<'EOF'
import hashlib, sys
from pathlib import Path
from huggingface_hub import snapshot_download
from leaguetst.rl4.llm.models import get
from leaguetst.rl4.llm.preflight import weights_manifest_path

spec, cache = get(sys.argv[1]), Path(sys.argv[2])
folder = Path(snapshot_download(spec.hf_id, revision=spec.revision, cache_dir=cache,
                                allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "tokenizer*"]))
lines = []
for path in sorted(p for p in folder.rglob("*") if p.is_file()):
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(folder)}")
weights_manifest_path(cache, spec).write_text("\n".join(lines) + "\n")
print(folder, len(lines), "files")
EOF
        chmod -R a-w "$HF"
        ;;
    env)
        need_gb 9
        mkdir -p "$RL4/env"
        python3.12 -m venv "$RL4/env/venv-vllm"
        "$RL4/env/venv-vllm/bin/pip" install --upgrade pip
        "$RL4/env/venv-vllm/bin/pip" install -r "$CODE/requirements-rl4-gpu.txt"
        "$RL4/env/venv-vllm/bin/pip" freeze > "$RL4/env/venv-vllm.freeze.txt"
        chmod -R a-w "$RL4/env/venv-vllm"
        ;;
    *) echo "weights or env" >&2; exit 2;;
esac
du -sh "$LEAGUETST/hf" "$RL4/env" 2>/dev/null || true
