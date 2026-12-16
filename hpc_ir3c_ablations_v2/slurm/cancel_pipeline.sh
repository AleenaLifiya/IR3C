#!/usr/bin/env bash
# Cancel every job this package submitted, by name.
for n in ir3c_verify ir3c_arm ir3c_eval ir3c_agg; do
  scancel -u "$USER" --name="$n" 2>/dev/null && echo "cancelled $n"
done
