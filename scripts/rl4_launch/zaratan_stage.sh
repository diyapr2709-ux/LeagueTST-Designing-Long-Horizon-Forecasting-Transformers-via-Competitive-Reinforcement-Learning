#!/bin/bash
# Owner-run, once, on a Zaratan login node (network is used here only, never inside a job): stage the pinned 8B weights
# and build the vLLM environment under the LeagueTST scratch folder, which counts against the msai635 group's quota
# (about 26 GiB free on 8 Dec 2026). The 8B weights take about 16.4 GB; the vLLM environment is kept as one packed copy
# (built, packed, the unpacked tree removed), so jobs unpack it to node-local /tmp; the 7B fallback is staged only after
# the 8B is removed, by the owner's dated decision. Every downloaded file is checked against the revision's published
# sha256 (the Hub's LFS sha256, or its git blob id for small files); the published list is written to
# weights_sha256.json for the owner to commit as leaguetst/rl4/llm/weights_sha256.json.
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
import json
from huggingface_hub import HfApi, snapshot_download
from leaguetst.rl4.llm.models import get
from leaguetst.rl4.llm.preflight import weights_manifest_path

spec, cache = get(sys.argv[1]), Path(sys.argv[2])
patterns = ["*.json", "*.safetensors", "*.txt", "merges.txt", "tokenizer*"]
info = HfApi().model_info(spec.hf_id, revision=spec.revision, files_metadata=True)
folder = Path(snapshot_download(spec.hf_id, revision=spec.revision, cache_dir=cache, allow_patterns=patterns))
published, lines = {}, []
for sibling in info.siblings:
    path = folder / sibling.rfilename
    if not path.is_file():
        continue
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if sibling.lfs is not None:
        if digest != sibling.lfs.sha256:
            raise SystemExit(f"{sibling.rfilename}: sha256 differs from the published LFS sha256")
    elif hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != sibling.blob_id:
        raise SystemExit(f"{sibling.rfilename}: content differs from the published blob id")
    published[sibling.rfilename] = digest
    lines.append(f"{digest}  {sibling.rfilename}")
weights_manifest_path(cache, spec).write_text("\n".join(lines) + "\n")
Path("weights_sha256.json").write_text(json.dumps({f"{spec.hf_id}@{spec.revision}": published}, indent=1,
                                                  sort_keys=True) + "\n")
print(folder, len(lines), "files match the published list; commit weights_sha256.json")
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
        tar -cf "$RL4/env/venv-vllm.tar" -C "$RL4/env" venv-vllm
        sha256sum "$RL4/env/venv-vllm.tar" > "$RL4/env/venv-vllm.tar.sha256"
        rm -rf "$RL4/env/venv-vllm"
        chmod a-w "$RL4/env/venv-vllm.tar" "$RL4/env/venv-vllm.tar.sha256"
        ;;
    *) echo "weights or env" >&2; exit 2;;
esac
du -sh "$LEAGUETST/hf" "$RL4/env" 2>/dev/null || true
