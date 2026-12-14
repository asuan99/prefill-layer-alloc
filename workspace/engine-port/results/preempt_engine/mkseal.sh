#!/bin/bash
# Regenerates PG_HARNESS_SHA256 (the sealed byte list of the pg gate).  Run from anywhere; commit the result BEFORE submitting.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
sha256sum results/preempt_engine/pg_spec.py results/preempt_engine/pg_runner.py results/preempt_engine/pg_analyze.py results/preempt_engine/pg_job.sh \
  results/preempt_engine/PG_RULES_2026-12-14.txt results/preempt_engine/preempt_config_nano_main_2026-12-14.json \
  src/multiplex/preempt_pb.py src/patches/preempt_pb_scheduler.patch scripts/bootstrap/sync_engine_tree.sh scripts/bootstrap/engine_digest.py \
  scripts/vessl/install_runtime.sh scripts/vessl/job_entry.sh scripts/vessl/engine_tree.py scripts/vessl/vessl.sg312.env env/devtree_manual_edits.patch \
  > results/preempt_engine/PG_HARNESS_SHA256
