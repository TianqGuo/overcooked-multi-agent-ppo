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
| `counter_circuit_o_1order` (curriculum, warm-started from `cramped_room`) | 10000 | **5.79** | broke through at episode 6740, see below |

See `results/plots/training_curves.png`, `curriculum_comparison.png`, and
`event_metrics.png` for the visual versions of the above.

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
the same 10000-episode budget), then climbed rapidly to a stable ~5.8
soups/episode. The warm-started policy already had the individual sub-skills
(pick up onion, carry, place in pot, pick up dish, deliver) from
`cramped_room`; once random exploration produced one fully-coordinated
success, PPO's policy gradient sharply reinforced that trajectory, producing
the S-curve visible in `curriculum_comparison.png`. Still below `cramped_room`
/ `coordination_ring` and a bit under the >=7 target -- currently extending
this run to see if it keeps improving.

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
