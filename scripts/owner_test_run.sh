#!/bin/bash
# The owner's single test evaluation of prereg/final_v2.json (A35 addendum 1: final_v2 replaces final_v1 once RQ3C
# passes its fallback check, which it did on 3 Dec), with the K0 vault step.
#
# CLAUDE.md rule 1 and the README's Protocol: the test split is read once, by the owner, from a committed
# prereg file; the automated session never reads test rows. So the owner runs this in Terminal, from the
# repository root:
#
#     bash scripts/owner_test_run.sh
#
# It asks for the vault password (hdiutil); nothing else needs typing. Steps:
#   1. Preconditions: AC power and a clean, committed tree (eval_test.py then checks the prereg, gate G3,
#      that the test split was never opened for this id, and that all 408 checkpoints reproduce their
#      registered validation MSE within 1e-6, before any test row is read).
#   2. K0, once: an AES-256 encrypted disk image (default ~/leaguetst_vault.dmg). The two full CSVs are
#      copied in, checked against data/trainval/MANIFEST.json (source_sha256), and the plain copies in
#      data/ are deleted (they can be downloaded again: scripts/download_data.py pins the same digests).
#      On a later run the existing vault is attached instead.
#   3. The evaluation, once, under caffeinate, reading the full CSVs from the mounted vault.
#   4. The vault is detached; the saved runs, their summary and results/test_access.log are committed
#      together, as eval_test.py asks.
#   5. The secondaries, computed from the committed saved runs only, each committed: A23's RevIN-twin test,
#      RQ3C's test (A35 addenda 1 and 4, scripts/rq3c_test.py) and the ratio reading (scripts/ratio_test.py with
#      the registered RQ3C pair as a descriptive extra pair).
# Afterwards the session runs the verifier's re-score from the committed files (eval_test.py --analyze-only)
# and logs K0 with its date.
set -euo pipefail
cd "$(dirname "$0")/.."
IMG="${LEAGUETST_VAULT_IMAGE:-$HOME/leaguetst_vault.dmg}"
VOL="/Volumes/LeagueTSTVault"
LOG="results/logs/test_run_status.txt"
PY=".venv/bin/python"
FILES=("ETT-small/ETTh1.csv" "illness/national_illness.csv")

say() { echo "$(date -Iseconds) $*" | tee -a "$LOG"; }

pmset -g batt | grep -q "AC Power" || { echo "Plug the Mac into AC power first."; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "The tree has uncommitted changes; commit them first."; exit 1; }
ID="final_v2"
git ls-files --error-unmatch "prereg/$ID.json" > /dev/null || { echo "prereg/$ID.json is not committed; the owner commits it first."; exit 1; }
# The test split is read once, under any id: refuse if any access was logged or any saved test run exists.
if [ -s results/test_access.log ] || compgen -G "results/final/test_*" > /dev/null; then
  echo "results/test_access.log has an entry or a results/final/test_* folder exists: the test split was already opened."
  echo "Only an interrupted run of the same id may continue, with: LEAGUETST_VAULT=$VOL $PY scripts/eval_test.py --prereg prereg/$ID.json --resume"
  exit 1
fi

detach() { hdiutil detach "$VOL" -quiet 2>/dev/null || true; }
trap detach EXIT

if [ ! -f "$IMG" ]; then
  say "K0: creating the encrypted vault $IMG (hdiutil asks for a new password twice)"
  hdiutil create -size 100m -fs APFS -encryption AES-256 -volname LeagueTSTVault "$IMG"
  hdiutil attach "$IMG" > /dev/null
  for f in "${FILES[@]}"; do
    mkdir -p "$VOL/$(dirname "$f")"
    cp "data/$f" "$VOL/$f"
  done
else
  say "K0: attaching the existing vault $IMG (hdiutil asks for its password)"
  hdiutil attach "$IMG" > /dev/null
fi

"$PY" - "$VOL" <<'EOF'
import hashlib
import json
import sys
from pathlib import Path

vault = Path(sys.argv[1])
manifest = json.loads(Path("data/trainval/MANIFEST.json").read_text())["datasets"]
for name, rel in (("ETTh1", "ETT-small/ETTh1.csv"), ("ILI", "illness/national_illness.csv")):
    digest = hashlib.sha256((vault / rel).read_bytes()).hexdigest()
    if digest != manifest[name]["source_sha256"]:
        sys.exit(f"{rel} in the vault is not the file the trainval copy was cut from")
print("vault files match data/trainval/MANIFEST.json")
EOF

for f in "${FILES[@]}"; do
  rm -f "data/$f"
done
say "K0: the two full CSVs are in the encrypted vault and no plain copy is left in data/"

say "evaluation: scripts/eval_test.py --prereg prereg/$ID.json (once)"
LEAGUETST_VAULT="$VOL" caffeinate -is "$PY" scripts/eval_test.py --prereg "prereg/$ID.json"
detach
trap - EXIT
say "evaluation finished; vault detached"

git add "results/final/test_$ID" "results/final/test_$ID.json" results/test_access.log "$LOG"
git commit -q -m "Test evaluation of prereg/$ID.json, run once by the owner from the encrypted vault (K0); saved runs, summary and test access log"

"$PY" scripts/revin_twin_test.py --prereg "prereg/$ID.json"
git add "results/final/test_${ID}_revin_twin.json"
git commit -q -m "A23 RevIN-twin secondary test, computed from the committed saved test runs"

"$PY" scripts/rq3c_test.py --prereg "prereg/$ID.json"
git add "results/final/test_${ID}_rq3c.json"
git commit -q -m "RQ3C secondary test (A35 addenda 1 and 4), computed from the committed saved test runs"

"$PY" scripts/ratio_test.py --prereg "prereg/$ID.json" --pair patchtst42_revin_off_ETTh1 patchtst42_bridge_ETTh1
git add "results/final/test_${ID}_ratio.json"
git commit -q -m "Ratio reading (Phase 0 of docs/RQ3_test_plan_2026-12-03.md; RQ3C pair descriptive), computed from the committed saved test runs"
say "done: ask the session for the verifier re-score (eval_test.py --analyze-only) and the K0 log"
