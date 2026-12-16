#!/bin/bash
# ============================================================================
# Follow-on supervisor: make sure the mixed-mask DCSRN variant (DCSRNmix_x{2,4,8})
# actually runs on BOTH target datasets.
#
# WHY THIS EXISTS. Two facts conspire to leave DCSRNmix unrun otherwise:
#   1. The chain process alive when DCSRNmix was added had already PARSED the old
#      `for M in DCSRN I3Net SAINT ArSSR` loop -- bash parses a function body whole at
#      definition time, so that invocation can never see the new model. Only a FRESH
#      chain process picks it up.
#   2. That chain was launched with PHASES="stage2_oaizib stage3 stage4 stage5 stage6
#      deliverables", which omits stage2_ixi, so IXI would never be topped up at all.
#
# It waits for the in-flight supervisor to finish, then starts a fresh supervisor over the
# FULL phase list. Every phase is idempotent and every training call resumes, so the
# already-finished work is skipped, not redone: only DCSRNmix trains, and the downstream
# stages re-aggregate and rebuild the reports with it included.
# ============================================================================
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
V2=$(pwd)
LOG="$V2/logs/dcsrnmix_topup.log"
WATCH_PID=${WATCH_PID:-1393659}          # the supervisor in flight when this was written

say() { echo "[topup $(date '+%F %T')] $*" | tee -a "$LOG"; }

say "waiting for supervisor PID $WATCH_PID to exit before starting the top-up"
while kill -0 "$WATCH_PID" 2>/dev/null; do sleep 300; done
say "supervisor $WATCH_PID is gone"

# Do not race a chain that is still shutting down, or one the supervisor left running.
for _ in $(seq 1 60); do
  if [ ! -d "$V2/.v2_chain.lock" ] && ! pgrep -f "run_v2_chain.sh" >/dev/null; then break; fi
  say "a chain is still active; waiting"
  sleep 60
done

if [ -d "$V2/.v2_chain.lock" ]; then
  say "REFUSING: $V2/.v2_chain.lock is still held after 60 min. Nothing started."
  exit 9
fi

say "starting a fresh supervisor over the full phase list (DCSRNmix now in the model loop)"
PHASES="stage2_ixi stage2_oaizib stage3 stage4 stage5 stage6 deliverables" \
  MAX_RESTARTS=8 ./supervise_chain.sh >> "$LOG" 2>&1
rc=$?
say "top-up supervisor exited $rc"
exit $rc
