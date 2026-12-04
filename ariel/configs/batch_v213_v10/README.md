# batch_v213_v10 — slope_dz null test, 8 independent AbacusSummit mocks

Purpose: measure the `slope_std_1` (reported as `slope_dz`) bias of `2color_v10`
on mocks that contain **no** redshift-dependent TF slope, so the DR2 data's
`slope_dz = 25.72 +/- 9.37` (2.7 sigma, run `DR2_TF_all_v11b`) can be read
either as a detection or as a reflection of the estimator's own bias.

One mock has already been run (`abacus_v213_v11a`, = ph000_r001, local CPU,
6.8 h, clean): `slope_dz = 9.145 +/- 7.729`, 90% CI [-3.400, 21.669].
The interval covers zero, so the model does not manufacture a drift outright,
but the central value is about a third of the data's and a single realization
cannot separate noise from a small positive bias. With 9 realizations the
standard error on the mean bias falls to ~7.7/3 ~= 2.6, which is enough to
decide whether the data's 2.7 sigma survives or softens toward ~1.4 sigma.

## Which files, and why phases rather than realizations

v2.1.3 provides 25 phases x 27 realizations (675 files). The `r` index varies
the observational/TF scatter draw on a **fixed** box, so r-variants share their
large-scale structure and their peculiar-velocity field; their `slope_dz`
estimates are correlated and averaging them does not beat down the 1/sqrt(N)
the way independent samples do. The `ph` index varies the initial-condition
phase, i.e. genuinely independent structure.

This batch therefore takes **ph001_r001 ... ph008_r001** — eight independent
phases — which together with the already-complete ph000_r001 gives 9.

| config | mock file | status |
|---|---|---|
| (`configs/abacus_v213_v11a.json`) | ph000_r001 | done, `slope_dz = 9.15 +/- 7.73` |
| `abacus_v213_ph001_r001_v10.json` .. `ph008` | ph001_r001 .. ph008_r001 | prepared, not submitted |

Each config differs from `configs/abacus_v213_v11a.json` in exactly two keys,
`run` and `fits_file`. Everything else — the selection box, `n_sigma`,
`target_main_count=13021`, `n_objects=5000`, `random_seed=42` and
`fixed_init` — is held fixed on purpose: the mock file is the only thing that
varies, so the spread across runs is mock-to-mock variance and nothing else.
`random_seed` stays at 42 for reproducibility; the subsampling draw differs
anyway because it indexes a different catalogue.

Pre-flight (2026-11-23): all eight files readable on CFS, all with the same
43-column schema as ph000, 170,992-188,034 rows each. `desi_data.py` hard-errors
when the post-cut count falls below `target_main_count`; ph000_r001 left 168,539
after the complete-sample stage, ~13x the 13,021 needed, so there is ample
margin on every file.

## No size cut

The mocks carry no galaxy-size column (verified for v2.0.8 through v2.1.3, and
again here across all nine files). The volume-limited angular-size cut applied
to the data in `DR2_TF_all_v11b` therefore cannot be reproduced on mocks, and
these runs omit it. This is a known, documented asymmetry between the two, not
an oversight: it is open with the v2.1.3 producers whether the parent BGS
catalogue that `BGS_INDEX` points into carries a size that could be joined in.

## Submitting (NOT yet authorized — Alex's call)

    bash slurm/batch_submit.sh configs/batch_v213_v10 4 --max-depth 8 --time 36:00:00

`batch_submit.sh` chains step4 -> step6 (1 node, 4 chains on 4 GPUs) -> step7
-> step8 per config, skips any run whose `output/<run>/.step8_done` exists, and
throttles to MAX_CONCURRENT step6 nodes queued at once. Each config reads its
own `"model": "2color_v10"`, so no `--model` flag is needed.

Two deliberate departures from this script's own docstring example
(`... configs/batch_v213_v10 1 --model 2color_v10 --metric pf`):

* **Do not pass `--metric pf`.** The docstring recommends it for v10, but
  Pathfinder fails catastrophically for this arm: started from `init_MAP.json`
  — a mode, where L-BFGS has no descent direction — it returned a metric of
  condition number 2.9e12. Both v11 arms were resubmitted without it. The
  identity-metric default is what the completed 6.8 h ph000 run used.
* **MAX_CONCURRENT 4, not 1.** Nine realizations at ~7 h each are worth
  parallelizing; 4 full GPU nodes at a time is a reasonable share.

**`max_depth` must be 8, not the default 10, and the walltime must be raised.**
The first production `step6_node` ever to run on NERSC (job 61752195, the
fixedslope arm, 2026-11-24) **timed out at 12 h having written nothing**: its
four chains reached only 760, 300, 270 and 180 of 2000 iterations, all still in
warmup, and `save_warmup=false` meant the CSVs held headers and zero draws.

The cause is **not** that the GPU is slow. An earlier revision of this file
claimed a 3x GPU penalty; that compared the GPU running `2color` against the
local CPU running `2color_v10` -- two different models -- and does not hold.
Measured per-gradient costs, with the model named:

| machine | model | gradient eval | note |
|---|---|---|---|
| NERSC A100 (job 61752195) | `2color` | 0.946 s | timed out in warmup at 12 h |
| local CPU | `2color` | 0.87-1.20 s | measured under load average 45.6 on 12 cores |
| local CPU | `2color_v10` | 0.325 s | the completed 6.7 h DR2_TF_all_v11b run |
| local CPU | `2color_v10` | 0.550 s | the completed 6.8 h ph000 mock run |

Same-model, the A100 and the local CPU are within ~10% of each other, and the
local figure is inflated by heavy contention (eight foreign Stan chains from
another project were running alongside), so on a quiet machine local is
somewhat faster but not by anything like 3x. Treat the two as comparable.

What the table actually shows is that **`2color` costs ~3x more per gradient
than `2color_v10`** on identical data (both arms' `input.json` share md5
`dbe7297306c69e92c75028e53ec4cdd3`). That is the opposite of the expected
ordering -- `2color` has 13 parameters to v10's 14 and is the `slope_std_1 = 0`
special case -- and it is unexplained. It is worth understanding before sizing
any run of the fixedslope arm, because it means the control arm is the
expensive one, not the cheap one. Part of the gap is contention, but not a 3x
part of it.

`max_depth=8` is safe and is the fix. The completed local v11b run never
exceeded **treedepth 4** post-warmup (51.2% at 3, 48.8% at 4, one draw at 2,
across 4000 draws), so the cap is not binding on the adapted sampler at all --
the 12 h was burned in warmup, where a still-tiny stepsize lets trajectories run
to the cap. Dropping 10 -> 8 cuts the worst-case trajectory 1023 -> 255
leapfrogs, a 4x reduction, without touching the sampler's converged behaviour.
This matches the rlshift precedent in `batch_submit.sh`'s own docstring (102
s/iter at depth 10 -> 56.8 h, versus 11.9 h at depth 8, no transition hitting
the cap).

Note also that 61752195's 12 h was a *submit-time* `-t 12:00:00`, not the 24 h
in `step6_node.sh`'s own header; `gpu_regular` permits up to 2 days, so there is
room. `batch_submit.sh --time HH:MM:SS` sets this for a whole batch (it is
mutually exclusive with `--debug`, which fixes its own 00:20:00). Projecting 61752195's rate with a 4x depth-8 saving gives ~8 h for its
fastest chain and ~33 h for its slowest, so **24 h is still not comfortably
safe and `-t 36:00:00` or more is the prudent setting** -- a step6 node's cost
is the same either way if it finishes early, and nothing is recoverable if it
does not.

**Where to run the mocks.** The mocks use `2color_v10`, the cheaper model, and
the completed ph000 run took 6.8 h on a local CPU at 0.550 s/gradient. Nine
realizations is therefore ~55 h serially on local -- no queue and no walltime
gamble, but serial, and it competes with whatever else is on the machine.
NERSC's advantage is running them in parallel across nodes, and at comparable
per-gradient cost that is a real advantage once the walltime is set so that a
node actually finishes. Submit ONE mock first and measure its depth-8 rate
before committing eight nodes.

One caveat on the exit codes: `check_rhat.py` currently returns FAIL whenever
any zero-variance parameter yields a non-finite R-hat, which the constant
`e_achrom[1..3]` always does. Until that is fixed, step7's exit status is not a
usable R-hat gate for these runs and the worst *finite* R-hat has to be read
out of the summary by hand.
