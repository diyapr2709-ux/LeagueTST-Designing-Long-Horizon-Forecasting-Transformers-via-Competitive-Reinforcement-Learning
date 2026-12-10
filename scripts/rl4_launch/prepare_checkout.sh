#!/bin/bash
# Make attempt 4's training checkout of one commit on Zaratan (A42.7): a sparse checkout under the attempt-4 root,
# never zrun's job layout, without results/, data/ or the held-out fingerprints (L1), then the pre-flight's checkout
# and symlink checks, then read-only. Light enough for the login node (no build, no model).
#
#   REMOTE=<repository the owner pushed> COMMIT=<40-character sha> bash scripts/rl4_launch/prepare_checkout.sh
set -euo pipefail
: "${REMOTE:?set REMOTE to the repository the owner pushed}"
: "${COMMIT:?set COMMIT to the 40-character sha}"
LEAGUETST=${LEAGUETST:-/scratch/zt1/project/msai635/user/diyapr/leaguetst}
CODE=$LEAGUETST/rl4/code/$COMMIT
if [ -e "$CODE" ]; then echo "$CODE exists; refusing to reuse it" >&2; exit 2; fi
mkdir -p "$LEAGUETST/rl4/code"
git clone --no-checkout --filter=blob:none "$REMOTE" "$CODE"
cd "$CODE"
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone '/*' '!/results/' '!/data/' '!/leaguetst/rl4/heldout_fingerprints.json'
git checkout --detach "$COMMIT"
if [ -e results ] || [ -e data ] || [ -e leaguetst/rl4/heldout_fingerprints.json ]; then
    echo "sparse checkout still holds results/, data/ or the fingerprints" >&2; exit 2
fi
LEAGUETST_FIREWALL_ROOTS="$LEAGUETST/data:$LEAGUETST/runs:$LEAGUETST/code" python3 - <<'EOF'
import os
from leaguetst.rl4.llm.firewall import symlink_problems
from leaguetst.rl4.llm.preflight import checkout_problems
problems = checkout_problems(".") + symlink_problems(".", os.environ["LEAGUETST_FIREWALL_ROOTS"].split(":"))
if problems:
    raise SystemExit("not a training checkout: " + "; ".join(problems))
print("training checkout ready")
EOF
chmod -R a-w "$CODE"
