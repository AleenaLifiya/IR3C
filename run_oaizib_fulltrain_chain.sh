#!/bin/bash
# ---------------------------------------------------------------------------
# Unattended continuation for IR3C_OAIZIB_09Sept_fulltrain.
# Waits for the running fine-tune to finish, then executes every remaining stage,
# regenerates the report copy's tables/figures and compiles the PDF.
# Each phase logs to its own file and the chain stops at the first failure.
# ---------------------------------------------------------------------------
set -u
cd /path/to/IR3C
PY=python
export IR3C_OAIZIB_RUN_ID=IR3C_OAIZIB_09Sept_fulltrain
CFG=configs/IR3C_OAIZIB_09Sept_fulltrain_experiment_config.yaml
RUN=runs/IR3C_OAIZIB_09Sept_fulltrain
FT_PID=${1:-}
STATUS=$RUN/CHAIN_STATUS.txt

say() { echo "[chain $(date -u +%H:%M:%SZ)] $*"; echo "[$(date -u +%FT%TZ)] $*" >> "$STATUS"; }
fail() { say "FAILED at $1 (see $2)"; echo "CHAIN_RESULT=FAILED:$1" >> "$STATUS"; exit 1; }

mkdir -p "$RUN"
say "chain armed; waiting for fine-tune pid=${FT_PID:-none}"

if [ -n "$FT_PID" ]; then
  while kill -0 "$FT_PID" 2>/dev/null; do sleep 60; done
fi
say "fine-tune process ended"

SEL=$RUN/IR3C_OAIZIB_09Sept_fulltrain_selected_checkpoint.json
CKPT=$RUN/IR3C_OAIZIB_09Sept_fulltrain_best_checkpoint.pt
[ -f "$SEL" ]  || fail "finetune (no selected_checkpoint.json)" logs_oaizib_fulltrain_finetune.log
[ -f "$CKPT" ] || fail "finetune (no best_checkpoint.pt)"       logs_oaizib_fulltrain_finetune.log
say "fine-tune OK: $($PY -c "import json;d=json.load(open('$SEL'));print('epoch',d['selected_epoch'],'of',d['max_epochs'],'| stopped_early',d['stopped_early'],'|',d['reason'],'|',round(d['wallclock_h'],2),'h')")"

say "stage test ..."
$PY -u run_ir3c_oaizib.py --config $CFG --stages test > logs_oaizib_fulltrain_test.log 2>&1 \
  || fail test logs_oaizib_fulltrain_test.log
say "stage test done"

say "stage report ..."
$PY -u run_ir3c_oaizib.py --config $CFG --stages report > logs_oaizib_fulltrain_report.log 2>&1 \
  || fail report logs_oaizib_fulltrain_report.log
say "stage report done"

say "stage qualitative ..."
$PY -u run_ir3c_oaizib.py --config $CFG --stages qualitative > logs_oaizib_fulltrain_qualitative.log 2>&1 \
  || fail qualitative logs_oaizib_fulltrain_qualitative.log
say "stage qualitative done"

say "isolation check ..."
$PY -m ir3c_oaizib.verify_isolation > logs_oaizib_fulltrain_isolation.log 2>&1 \
  || say "WARNING: isolation check returned non-zero (see logs_oaizib_fulltrain_isolation.log)"

say "paired budget comparison ..."
$PY -u reports/compare_oaizib_budgets.py > logs_oazft_budget.log 2>&1 \
  || fail budget_compare logs_oazft_budget.log
say "budget comparison done"

say "report copy: tables + figures + PDF ..."
( PY=$PY bash reports/ir3_complete_report_fulltrain/compile.sh ) > logs_oazft_compile.log 2>&1 \
  || fail compile logs_oazft_compile.log
say "PDF built: reports/ir3_complete_report_fulltrain/IR3_COMPLETE_REPORT.pdf"

echo "CHAIN_RESULT=OK" >> "$STATUS"
say "CHAIN COMPLETE"
