#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/data2/users/lr4617/ddlp_minimal"
RUN_DIR="/data2/users/lr4617/ddlp_minimal/outputs/020526_211047_twobody_ddlp_minimal_off_cnt_BIG_r3_t30_latent_decoupled_partial"
BASE_CONFIG="$RUN_DIR/hparams.json"
SAVES_DIR="$RUN_DIR/saves"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_ddlp_minimal}"

if [[ ! -f "$BASE_CONFIG" ]]; then
  echo "Missing base config: $BASE_CONFIG" >&2
  exit 1
fi

if [[ ! -d "$SAVES_DIR" ]]; then
  echo "Missing saves directory: $SAVES_DIR" >&2
  exit 1
fi

CKPT="$("$PYTHON_BIN" - "$SAVES_DIR" <<'PY'
import glob
import os
import sys

import torch

saves_dir = sys.argv[1]
paths = sorted(glob.glob(os.path.join(saves_dir, "*.pth")))
if not paths:
    print("")
    raise SystemExit(0)

best = None
for p in paths:
    try:
        payload = torch.load(p, map_location="cpu")
        epoch = int(payload.get("epoch", -1)) if isinstance(payload, dict) else -1
    except Exception:
        epoch = -1
    mtime = os.path.getmtime(p)
    # Prefer highest epoch; break ties with newest mtime.
    candidate = (epoch, mtime, p)
    if best is None or candidate > best:
        best = candidate

print(best[2] if best is not None else "")
PY
)"

if [[ -z "$CKPT" ]]; then
  echo "No checkpoint (.pth) found in $SAVES_DIR" >&2
  exit 1
fi

echo "Resuming from checkpoint: $CKPT"

TMP_CONFIG="$("$PYTHON_BIN" - "$BASE_CONFIG" "$CKPT" <<'PY'
import json
import os
import sys
import tempfile

base_config = sys.argv[1]
ckpt = sys.argv[2]

with open(base_config, "r") as f:
    cfg = json.load(f)

cfg["load_model"] = True
cfg["pretrained_path"] = ckpt

fd, tmp_path = tempfile.mkstemp(prefix="ddlp_resume_twobody_decoupled_partial_t30_", suffix=".json")
os.close(fd)
with open(tmp_path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")

print(tmp_path)
PY
)"

cleanup() {
  rm -f "$TMP_CONFIG"
}
trap cleanup EXIT

mkdir -p "$MPLCONFIGDIR"
cd "$PROJECT_ROOT"
MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" train_ddlp.py -d "$TMP_CONFIG"
