#!/bin/bash
# Stages 2 and 3: run the regression tests and the generated tests on every candidate patch (in Apptainer sandboxes);
# results are written back into the trajectory files. R2E_TESTGEN_PATCHES may point at a parquet of generated test
# patches (columns docker_image, test_patches); by default the released R2E-Gym/R2E-TestgenAgent-Patches are used.
set -euo pipefail
R2E_DIR=${R2E_DIR:?path to the patched R2E-Gym checkout}
TRAJ_GLOB=${TRAJ_GLOB:?glob of candidate trajectory files, e.g. "traj/deepswe/deepswe_run*_T1.0.jsonl"}
WORKERS=${WORKERS:-12}
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
TRAJ_GLOB=$(abs "$TRAJ_GLOB")
export R2E_REPRO_CKPT=$(abs "${R2E_REPRO_CKPT:-./eb_ckpt.jsonl}")     # makes the generated-test stage resumable
if [ -n "${R2E_TESTGEN_PATCHES:-}" ]; then export R2E_TESTGEN_PATCHES=$(abs "$R2E_TESTGEN_PATCHES"); fi
cd "$R2E_DIR"
python src/r2egym/agenthub/verifiers/run_eb_verifier.py --traj_file_glob "$TRAJ_GLOB" --max_workers $WORKERS
