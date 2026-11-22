#!/bin/bash
# Local production sample: DR2_TF_all_v11b_fixedslope (2color), volume-limited size cut.
# Control arm: the slope_std_1 = 0 special case of 2color_v10.
# Identity metric adapted during warmup (no METRIC=pf), matching NERSC 61752195.
cd /Users/akim/Projects/TFPV/ariel
R=DR2_TF_all_v11b_fixedslope
M=2color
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
