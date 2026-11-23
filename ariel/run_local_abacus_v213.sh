#!/bin/bash
# Local production sample: abacus_v213_v11a (2color_v10) on one v2.1.3 mock file.
# Null test for slope_dz: the mock has no built-in TF slope drift, so a
# detection here would indicate the model manufactures one.
# NOTE: mocks carry no size column, so this sample is magnitude-limited
# (haty -21.5/-19.0), NOT volume-limited by angular size like the v11b data.
# Identity metric adapted during warmup (no metric_file), as for v11b.
cd /Users/akim/Projects/TFPV/ariel
R=abacus_v213_v11a
M=2color_v10
for CH in 1 2 3 4; do
  ./${M} sample num_warmup=1000 num_samples=1000 \
      adapt delta=0.9 save_metric=1 \
      algorithm=hmc engine=nuts max_depth=10 metric=dense_e \
      id=$CH \
      data file=output/$R/input.json \
      init=output/$R/init_MAP.json \
      output file=output/$R/${M}_${CH}.csv refresh=10 \
      > output/$R/local_chain${CH}.log 2>&1 \
    && touch output/$R/.local_chain${CH}_done &
done
wait
echo "ALL CHAINS EXITED $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> output/$R/local_run.log
