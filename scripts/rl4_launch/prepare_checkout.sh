#!/bin/bash
# Make the training checkout for one commit: a sparse checkout without results/ or data/ (critic item 7b),
# then the preflight's checkout check. Light enough for the submission node (no build, no model).
#
#   REMOTE=<git url or path the owner pushed to> COMMIT=<sha> bash scripts/rl4_launch/prepare_checkout.sh
set -euo pipefail
: "${REMOTE:?set REMOTE to the repository the owner pushed}"
: "${COMMIT:?set COMMIT to the 40-character sha}"
RL4=/fs/nexus-scratch/diyapr/leaguetst/rl4
CODE=$RL4/code/$COMMIT
if [ -e "$CODE" ]; then echo "$CODE exists; refusing to reuse it" >&2; exit 2; fi
mkdir -p "$RL4/code"
git clone --no-checkout --filter=blob:none "$REMOTE" "$CODE"
cd "$CODE"
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone '/*' '!/results/' '!/data/'
git checkout --detach "$COMMIT"
if [ -e results ] || [ -e data ]; then echo "sparse checkout still holds results/ or data/" >&2; exit 2; fi
python3 - <<'EOF'
from leaguetst.rl4.llm.preflight import checkout_problems
problems = checkout_problems(".")
if problems:
    raise SystemExit("not a training checkout: " + "; ".join(problems))
print("training checkout ready")
EOF
chmod -R a-w "$CODE"
