#!/bin/bash
# Writes SV_HARNESS_SHA256 (the sealed byte list of the serving comparison).  DO NOT RUN before the user approves PREREG_SERVE rev1 and the harness audit is done; commit the result BEFORE submitting.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
sha256sum results/preempt_engine/sv_sim_refs.py results/preempt_engine/SV_SIM_REFS_2026-12-15.json results/preempt_engine/sv_spec.py results/preempt_engine/sv_runner.py results/preempt_engine/sv_analyze.py results/preempt_engine/sv_job.sh \
  results/preempt_engine/pg_analyze.py results/preempt_engine/pg_spec.py results/preempt_engine/preempt_config_nano_main_2026-12-14.json \
  results/preempt/pf_runner.py results/preempt/pf_spec.py results/preempt/pf_trace.py results/preempt/pf_analyze.py results/preempt/pf_logparse.py results/preempt/pf_rules.py \
  results/xfer_time/xt_runner.py results/xfer_time/xt_spec.py results/preempt_sim/ps_metrics.py scripts/costmodel/analytic_terms.py \
  src/multiplex/preempt_pb.py src/patches/preempt_pb_scheduler.patch scripts/bootstrap/sync_engine_tree.sh scripts/bootstrap/engine_digest.py \
  scripts/vessl/install_runtime.sh scripts/vessl/job_entry.sh scripts/vessl/vessl.sg312.env env/devtree_manual_edits.patch \
  > results/preempt_engine/SV_HARNESS_SHA256
