# CS7642 Project 3 -- Overcooked (Self-Play PPO)

Self-play PPO with a shared policy, trained on the 3 required Overcooked
layouts (`cramped_room`, `coordination_ring`, `counter_circuit_o_1order`),
plus 3 ablations (independent policy, sparse-only reward, curriculum
warm-start). See `Requirements.md` for the full assignment spec.

## Module layout

```
envs/wrapper/        Overcooked env wrapper + reward-alignment smoke test
ppo/agent/            ActorCritic network, rollout buffer (GAE), PPOAgent
ppo/train/             train.py / eval.py + shell runners
ablations/             one subfolder per ablation, each with its own run.sh
plots/                  plotting scripts, one subfolder per plot
results/                 all generated output (gitignored where large/binary)
```

## Commands

One-time setup:
```bash
./get_env.sh                       # uv-managed .venv (Python 3.8), installs torch + overcooked_ai
./envs/wrapper/smoke_test.sh       # sanity-checks the env wrapper
```

Primary approach (self-play PPO, shared policy, fixed hyperparameters across
layouts -- only `--episodes` varies):
```bash
./ppo/train/run_all_layouts.sh     # trains all 3 layouts sequentially
# or individually:
./ppo/train/train.sh --layout cramped_room --episodes 5000
./ppo/train/train.sh --layout coordination_ring --episodes 8000
./ppo/train/train.sh --layout counter_circuit_o_1order --episodes 10000
```

Evaluate a checkpoint over >=100 episodes:
```bash
./ppo/train/eval.sh --layout cramped_room \
    --checkpoint results/ppo/cramped_room/shared/checkpoint_final.pt --episodes 100
```

Ablations:
```bash
./ablations/independent_policy/run.sh --episodes 5000
./ablations/reward_shaping/run.sh --episodes 5000
./ablations/curriculum/run.sh --episodes 5000
```

Plots (see `plots/` for details):
```bash
./plots/training_curves/run.sh          # results/plots/training_curves.png
./plots/curriculum_comparison/run.sh    # results/plots/curriculum_comparison.png
./plots/event_metrics/run.sh            # results/plots/event_metrics.png
./plots/curriculum_diagnostics/run.sh   # results/plots/curriculum_diagnostics.png
```

For long runs, always background + redirect output so progress survives a
terminal loss:
```bash
nohup ./ppo/train/train.sh --layout <layout> --episodes <N> > run_log.txt 2>&1 &
```

## Results so far

Fixed hyperparameters for every run below: `lr=3e-4, gamma=0.99,
gae_lambda=0.95, clip_eps=0.2, entropy_coef=0.01, value_coef=0.5,
n_steps=2048, hidden_dim=128, update_epochs=4, minibatch_size=256`.

| Layout | Episodes | Mean soups/ep (last 200) | Notes |
|---|---|---|---|
| `cramped_room` | 5000 | **10.84** | learned smoothly, well above the >=7 target |
| `coordination_ring` | 8000 | **9.87** | learned smoothly, well above the >=7 target |
| `counter_circuit_o_1order` (cold start) | 10000 | **0.00** | never delivered a single soup -- see below |
| `counter_circuit_o_1order` (curriculum, warm-started from `cramped_room`, chained extensions) | 19000 total | **~7.7-7.8** (plateau) | broke through at episode 6740, see below |

![Training curves for all 3 layouts](results/plots/training_curves.png)

![Cold start vs curriculum warm start](results/plots/curriculum_comparison.png)

![Per-event metrics for all 3 layouts](results/plots/event_metrics.png)

![Curriculum chain diagnostics: soups, entropy, policy loss, value loss](results/plots/curriculum_diagnostics.png)

### The counter_circuit_o_1order failure and the curriculum fix

Cold-start self-play PPO on `counter_circuit_o_1order` never learned to
deliver a soup across the full 10000-episode budget. Policy entropy
collapsed from ~1.78 (near-uniform over 6 actions) to ~0.2-0.3 within the
first ~1500 episodes while soup deliveries stayed at exactly zero the whole
run -- a premature-convergence failure mode: the shared policy locked onto a
confident but unproductive behavior (per `event_metrics.png`, it kept
picking up onions at a steady rate but never chained a full
onion -> pot -> dish -> deliver sequence) before ever discovering the sparse
delivery reward on this layout, which requires a longer coordination
sequence (agents hand items across a counter) than `cramped_room`.

Curriculum warm-starting `counter_circuit_o_1order` from the completed
`cramped_room` checkpoint (see `ablations/curriculum/`) fixed this, but not
immediately: soup delivery stayed at zero until episode 6740 (~67% through
the first 10000-episode budget), then climbed rapidly. The warm-started
policy already had the individual sub-skills (pick up onion, carry, place in
pot, pick up dish, deliver) from `cramped_room`; once random exploration
produced one fully-coordinated success, PPO's policy gradient sharply
reinforced that trajectory, producing the S-curve visible in
`curriculum_comparison.png`.

To check whether it would keep improving, the run was repeatedly extended --
each extension warm-started from the previous extension's own
`checkpoint_final.pt` (same mechanism as the original curriculum warm start,
just chained), all using the same fixed hyperparameters:

| Segment | Episodes | Cumulative episodes | Mean soups/ep (last 200 of segment) |
|---|---|---|---|
| Original curriculum run | 10000 | 10000 | 5.79 |
| +1000 (extended) | 1000 | 11000 | 5.97 |
| +1000 (extended2) | 1000 | 12000 | 6.49 |
| +1000 (extended3) | 1000 | 13000 | 6.91 |
| +1000 (extended4) | 1000 | 14000 | 7.07 |
| +3000 (extended5) | 3000 | 17000 | 7.75 |
| +2000 (extended6) | 2000 | 19000 | **7.76** |

It kept climbing through 14000 episodes, crossed the >=7 target at
extended4, then plateaued: extended5 (3000 episodes) and extended6 (2000
episodes) both landed in the same ~7.4-7.8 band with no further trend (see
the flat right-hand side of `curriculum_comparison.png` and the "Mean
soups/episode" panel of `curriculum_diagnostics.png`). Policy entropy in
that same diagnostics plot stabilizes around ~0.4 rather than collapsing
further, consistent with the policy having settled into a genuine (not
degenerate) equilibrium rather than still searching. Final result: **~7.7-7.8
soups/episode**, comfortably above target, treated as this layout's ceiling
under the current fixed hyperparameters.

Note on `curriculum_diagnostics.png`: it only covers cumulative episodes
11000-19000 (the `extended2`-`extended6` segments), because those were the
only runs whose console output was redirected to a log file. The original
10000-episode curriculum run (which contains the actual breakthrough at
episode 6740) and the first `extended` run were launched without output
redirection, so their per-update policy_loss/value_loss/entropy history was
never captured -- only their per-episode soup counts survive, via
`training_log.csv`, which is what `curriculum_comparison.png` uses instead.
Same story for the primary cold-start runs (`cramped_room`,
`coordination_ring`, `counter_circuit_o_1order` cold start): their console
log (`log_file.txt`) was lost partway through this project, so no
loss/entropy curves are available for them either -- only the per-episode
event counts in `event_metrics.png`.

## Problems / troubleshooting

- **gym/pygame/pkg_resources warnings on every run** -- cosmetic, from
  `overcooked_ai`'s pinned `gym==0.25.2` and its dependencies. No effect on
  correctness; not worth suppressing.
- **`torch.load` FutureWarning** -- fixed by passing `weights_only=True` in
  `PPOAgent.load()`.
- **Shared-policy/independent-policy checkpoint corruption risk** -- fixed by
  embedding `shared_policy`/`obs_dim`/`action_dim`/`hidden_dim` in the
  checkpoint and adding `PPOAgent.from_checkpoint()`, which constructs a
  matching agent before loading instead of trusting the caller.
- **`env/` module silently gitignored** -- the parent repo's `.gitignore` has
  a blanket `env/` rule for virtualenvs that also matched our real source
  folder. Renamed to `envs/`.
- **WSL2 froze overnight during a long training run (SIGBUS in
  `pt_main_thread`, machine required a hard reboot)** -- root cause looked
  like the whole Windows host stalling (WSL-Windows agent connection dropped
  several minutes before the crash), not a training bug. Fixed on the
  Windows side by disabling sleep/hibernate while plugged in; no repeat
  since.
- **`train.sh` / `eval.sh` silently wrote results under `ppo/train/results/`
  instead of the project-root `results/`** -- both scripts `cd` into their
  own directory to locate themselves but never `cd` back to the project
  root before invoking Python, so `train.py`'s relative default
  `results-dir` resolved against the wrong cwd. This was originally
  misdiagnosed as the WSL2 crash losing data; it turned out the data was
  never lost, just misplaced. Fixed by adding `cd "${ROOT}"` in both
  scripts before the python invocation; verified by invoking `train.sh` from
  an unrelated cwd (`/tmp`) and confirming output still lands at
  `results/...` under the project root. All prior misplaced runs were moved
  to their correct locations.
- **GPU**: enabling GPU (RTX 4090, confirmed visible via `nvidia-smi` after
  enabling GPU passthrough in WSL2) does not meaningfully speed up this
  workload -- the bottleneck is single-threaded Python env-stepping in
  `overcooked_ai`, not the tiny 2-layer MLP's forward/backward pass. The
  venv's torch build is still CPU-only (`torch==2.4.1+cpu`); training
  continues to run with `--device cpu`.
- **Lost console logs for some runs -> no loss/entropy plots for them** --
  `train.py` only writes per-episode event counts to `training_log.csv`;
  per-update `policy_loss`/`value_loss`/`entropy` only ever go to stdout, so
  they only survive if stdout was redirected to a file. The primary
  cold-start runs' console log (`log_file.txt`) was lost partway through
  this project, and the original 10000-episode curriculum run plus its first
  1000-episode extension were both launched without redirection. Net effect:
  `curriculum_diagnostics.png` only covers the later, redirected segments
  (cumulative episodes 11000-19000); no equivalent diagnostics plot exists
  for the primary layouts or for the curriculum run's actual breakthrough
  (episode 6740). Soup-delivery curves are unaffected since those come from
  `training_log.csv`, which is always written regardless of console
  redirection. Lesson applied going forward: always background + redirect
  long runs (`> some_log.txt 2>&1`), as already noted above.
