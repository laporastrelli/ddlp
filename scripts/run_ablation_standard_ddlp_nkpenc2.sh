#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3}"
CONFIG="/data2/users/lr4617/ddlp/configs/twobody_minimal_off_cnt_nkpenc2.json"

cd /data2/users/lr4617/ddlp
"${PYTHON_BIN}" /data2/users/lr4617/ddlp/train_ddlp.py -d "${CONFIG}"
