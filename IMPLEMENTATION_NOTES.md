# Implementation Notes: PPO Code Walkthrough

Notes from a detailed code-review discussion of the PPO implementation --
what each piece does, why it's structured this way, and common points of
confusion when reading it for the first time. See `README.md` for setup/
commands/results and `Requirements.md` for the assignment spec.

## 1. `ppo/agent/networks.py` -- `ActorCritic`

One network, not two: a shared 2-layer Tanh MLP trunk (`obs -> 128 -> 128`)
feeds two separate small linear heads reading off the *same* feature vector --
a 6-way policy-logit head and a scalar value head (`forward()`). This is the
standard PPO "shared-trunk actor-critic" design (as in the original PPO
paper, OpenAI Baselines, CleanRL), not the alternative of two fully
independent networks. The intuition: a useful representation of "what's
going on in this Overcooked state" is largely the same question whether
you're picking an action or estimating its value, so sharing the trunk is
more parameter-efficient.

Orthogonal init with a small gain (`0.01`) specifically on the policy head
means the initial policy starts close to uniform-random rather than
confidently-wrong (`_orthogonal_init`, permitted by Requirements.md 2.7).

**Do not confuse this with `shared_policy` in `PPOAgent`** -- that's a
different kind of sharing (the two *players* using the same `ActorCritic`
instance vs. two separate instances), independent of the always-on
actor/critic trunk sharing described above.

## 2. `ppo/agent/buffer.py` -- `RolloutBuffer` and GAE

**"Stream" = agent/seat index (0 or 1), not a parallel-environment index.**
There is exactly one `Overcooked-v0` environment instance and one episode
being played at a time -- no vectorized/parallel envs. "Stream" exists
because Overcooked is 2-player: every single env step produces *two*
transitions (one per seat) that must be kept in separate lists, since GAE
needs a clean per-agent trajectory (seat 0's reward/value sequence can't be
interleaved with seat 1's).

**`compute_gae` never masks on `done`.** Overcooked episodes always end via
the fixed 400-step horizon (a truncation), never a true terminal state
(Requirements.md 2.2). Zeroing the GAE bootstrap at episode boundaries would
introduce the well-known "time limits in RL" bias; instead the value
function is always bootstrapped through episode boundaries. `dones` is
stored only so `train.py` can segment the stream into episodes for logging,
never used in the advantage math itself.

**Division of labor across files** (a common point of confusion when
reading `buffer.py` alone -- `add()` looks "unused" because it's never
called from within this file):
- `train.py`'s `collect_rollout()` calls `buffer.add(...)` once per seat per
  step, *while* actually stepping the environment.
- `ppo_agent.py`'s `update()` calls `buffer.get_batch(...)` afterward, which
  internally calls `compute_gae()` and then flattens/concatenates the
  requested streams into training-ready tensors. `get_batch` does not run
  the rollout and does not store anything persistent -- it just reads
  whatever `add()` already wrote and returns a fresh batch dict each call.
- `train.py` then calls `buffer.reset()` to clear it before the next rollout.

**Advantages come from `compute_gae`/`get_batch`, not from `self.optimizers`.**
The optimizers (`torch.optim.Adam`) only ever consume an already-built loss
tensor to update network weights -- they play no role in producing
advantages. Inside `PPOAgent.update()`, `buffer.get_batch(...)` (which
computes advantages) always runs *before* `_ppo_update(...)` (which builds
the loss from those advantages and only then calls `optimizer.step()`).

## 3. `ppo/agent/ppo_agent.py` -- `PPOAgent`

**`shared_policy=True`**: `self.networks = [net, net]` -- literal Python list
*aliasing*, both slots pointing at the same object, not two copies. That's
what makes "shared policy" work: updating one slot's parameters via its
optimizer also updates the other, since they're the same object in memory.
(This aliasing is also why a mismatched checkpoint load could silently
corrupt state -- see the `from_checkpoint`/`load` guard below.)

**`shared_policy=False`**: two fully separate `ActorCritic` instances and
optimizers, each trained only on its own seat's data.

**`update()`** builds one or two "jobs" (`network, optimizer, stream indices`)
depending on `shared_policy`, then for each job: `data =
buffer.get_batch(...)` (computes advantages) -> `_ppo_update(net, optimizer,
data)` (builds the clipped-surrogate loss and steps the optimizer).

**`_ppo_update()`** is the actual PPO-clip loop: `update_epochs` (4) full
passes over the batch, each epoch reshuffled into `minibatch_size` (256)
chunks. Per minibatch: importance ratio `exp(new_logprob - old_logprob)`,
clipped surrogate `min(ratio*adv, clip(ratio, 1+/-eps)*adv)`, MSE value
loss, entropy bonus subtracted, gradient-clipped Adam step. `evaluate_actions`
is re-run fresh every minibatch/epoch -- it evaluates the *old* stored
actions under the *current* (already-updated-a-few-times-this-call) network,
which is exactly what the importance ratio requires.

**Hardcoded to exactly 2 agents.** Not a bug, just not written to
generalize: `self.networks`/`self.optimizers` are always 2-element lists,
`act(obs, seat)` assumes `seat in {0, 1}`, `update()`'s independent-mode
branch literally writes `range(2)`, and `RolloutBuffer(num_streams=2)`
defaults to 2 from `train.py`. Reusing this for an N-player env would need
`num_agents` threaded through as a real parameter.

**`save`/`load`/`from_checkpoint`**: checkpoints self-describe
(`shared_policy`/`obs_dim`/`action_dim`/`hidden_dim` embedded in the saved
file). `load()` raises if the checkpoint's `shared_policy` doesn't match the
agent's -- without this guard, loading a mismatched checkpoint into the
aliased shared-mode networks could silently corrupt state. `from_checkpoint`
reads the checkpoint first and constructs a matching agent automatically,
which is why `eval.py` uses it instead of manual construction + `load`.

## 4. `ppo/train/train.py`

**Two separate `agent.act()` call sites, different purposes:**
- `collect_rollout()` calls it once per step for the *current* observation,
  storing all three returned values (action executes in the env, logprob is
  needed later for the PPO ratio, value is needed for that step's GAE delta).
- `bootstrap_value()` calls it *once*, after the `n_steps` loop ends, on the
  observation immediately *after* the last stored transition -- a state that
  was never executed/stored. Only the value estimate (`[2]`) is kept; the
  action/logprob are discarded. This exists purely because GAE's recursion
  needs a value estimate for "the state after the last stored step" to
  bootstrap the final delta (see `buffer.py:56`, `values[t+1]`).

**`n_steps` is rollout-batch size, not episode length.** Episode length is
fixed by the environment (`HORIZON = 400`) and is unrelated to `n_steps`
(default 2048). Since 2048 isn't a multiple of 400, one `collect_rollout`
call almost always spans several full episodes plus a partial one; the
partial episode's remaining steps get picked up by the *next*
`collect_rollout` call (which is why it returns `(obs0, obs1)` instead of
always starting from a fresh reset).

**One rollout at a time, never combined across training iterations.** Each
`collect_rollout` call produces exactly one rollout (`n_steps` timesteps x 2
streams). `get_batch` only concatenates the *streams* within that one
rollout (agents 0 and 1), not separate rollouts from different points in
training. After `agent.update()` finishes its `update_epochs` passes over
one rollout, `buffer.reset()` throws that data away completely before the
next rollout is collected -- old rollouts are never kept or mixed with new
data. This is what makes PPO **on-policy** (as opposed to **off-policy**
algorithms like DQN/SAC, which keep a long-lived replay buffer and
deliberately reuse old data from older policy versions). Note: on-policy vs.
off-policy (whose data can be trained on) is a different axis from online
vs. offline RL (whether the agent gets to keep interacting with the
environment at all during training) -- this project is both on-policy and
online, but "on-policy" is the property that actually explains why the
rollout gets discarded after use.

**`np.random.seed(args.seed)` matters in two places**, not just one:
- `_ppo_update`'s `np.random.shuffle(idx)` (minibatch reshuffling).
- Overcooked's own `env.reset()` internally does
  `self.agent_idx = np.random.choice([0, 1])` (confirmed directly in the
  installed `overcooked_ai_py` source) -- i.e. NumPy's global RNG also
  controls which physical seat gets `both_agent_obs[0]` each episode, which
  is the exact randomness that makes the `agent_idx` reward-realignment
  logic necessary in the first place. `torch.manual_seed(args.seed)`
  (seeded separately) controls network init and `Categorical.sample()`
  action selection -- a different RNG entirely, hence two separate seed
  calls.

## 5. `ppo/train/eval.py`

Structurally simpler than `train.py` -- no buffer, no `agent.update()`, pure
inference (`agent.act()` is wrapped in `@torch.no_grad()`). `run_episode()`
is the eval-time analog of one episode inside `collect_rollout`, but
discards logprob/value (`a0, _, _ = agent.act(...)`) since nothing is being
trained. Builds the env with `use_reward_shaping=False` unconditionally,
since the only reported metric is the sparse team return
(`team_return / 20.0` soups) -- shaping never affects that number, so
there's no reason to expose a shaping flag here. Uses
`PPOAgent.from_checkpoint()` specifically so it never needs to already know
whether a given checkpoint is `shared` or `independent` mode.

## 6. `envs/wrapper/smoke_test.py`

Not part of training -- a standalone correctness check for the
`agent_idx` reward-realignment logic in `overcooked_env.py`. For every
random step it asserts `(r0 - team_r) == raw_shaped[<correct index for the
current agent_idx>]`, which fails immediately if the realignment ever picks
the wrong index. `saw_reversal_difference` (did the two raw shaped values
ever actually differ) is a sanity check on the *test itself* -- if they were
always coincidentally equal, the assertions above would pass even with
broken realignment logic.

## 7. `ablations/` -- each ablation toggles exactly one `train.py` flag

All three ablation scripts call `train.py` directly (with an absolute
`--results-dir`, so they were never affected by the `train.sh`/`eval.sh`
relative-path bug described in `README.md`). Given everything above, each
one reduces to a single flag whose effect is already understood:

- **`independent_policy/run.sh`**: `--policy-mode independent` -> the
  `shared_policy=False` branch of `PPOAgent.__init__` (two separate
  networks/optimizers instead of one shared/aliased pair).
- **`reward_shaping/run.sh`**: `--no-reward-shaping` -> `make_env` zeroes
  out `DEFAULT_REWARD_SHAPING` and `step_both_agents` also force-zeroes the
  shaped component, so training runs on the sparse +20-per-soup team reward
  only, with no partial credit for intermediate sub-goals (placing an
  onion, grabbing a dish, etc.). Reward shaping is a real, deliberate
  tradeoff: it makes a sparse-reward task learnable in reasonable time by
  giving denser signal for partial progress, at the cost of some risk of
  biasing the policy toward whatever the shaping happens to reward (not
  actually a problem with the values used here, but a real general risk).
- **`curriculum/run.sh`**: `--curriculum-init <checkpoint path>` ->
  `agent.load(...)` right after constructing a fresh `PPOAgent`, overwriting
  its just-initialized weights with a previous run's learned weights before
  training starts (only the network `state_dict` transfers; the optimizer
  always starts fresh). Mechanically this is the exact same "warm start from
  an existing checkpoint" operation used to chain the plateau-confirmation
  extensions (`extended2` from `extended`'s checkpoint, etc.) -- the
  ablation script just applies it in the specific "easy layout ->
  hard layout" direction as its intended experiment.

**Status as of this writing: all 3 ablations have real training data**
(see `README.md`'s results tables for exact numbers and plots).
`independent_policy` and `reward_shaping` were initially only smoke-tested
(`--episodes 2`) before being run for real later, 2000 episodes/layout each.
Headline results: independent policy learns noticeably slower than shared
policy on both layouts the primary approach succeeds on; sparse-only reward
(no shaping) causes **complete failure on all 3 layouts**, including
`cramped_room`, which the shaped primary run solves easily -- a stronger
result than expected, suggesting shaping isn't just faster here but
necessary for learning to occur at all within a reasonable budget.

One operational hazard worth remembering: `independent_policy/run.sh` and
`reward_shaping/run.sh` were first launched in parallel to save wall-clock
time, which crashed `independent_policy` with
`_pickle.UnpicklingError: pickle data was truncated`. Root cause:
`overcooked_ai_py` caches each layout's "motion planner" as a pickle file
inside the venv's own site-packages directory (shared globally across every
process using that venv, not per-run, with no file locking), and both
scripts process layouts in the same order (`cramped_room` first), so both
processes tried to compute-and-write the same cache file at nearly the same
moment. Fix: never run more than one training script at a time. See
`README.md`'s Problems/troubleshooting section for the full writeup.

## 8. What `cramped_room` / `coordination_ring` / `counter_circuit_o_1order` are

Layout names -- fixed kitchen maps built into the `overcooked_ai` package,
not algorithms or hyperparameters. Defined as `REQUIRED_LAYOUTS` in
`envs/wrapper/overcooked_env.py`, used as `--layout` choices in `train.py`,
and loaded via `OvercookedGridworld.from_layout_name(layout, ...)`. Every
approach (primary run and every ablation) trains/evaluates separately on
all 3, since the assignment requires results on all 3.

They differ physically, which is why difficulty differs so much:
- **`cramped_room`**: small single room, both agents can reach every
  station -- minimal coordination required, an agent can nearly complete
  the full onion->pot->dish->deliver chain alone.
- **`coordination_ring`**: ring-shaped shared path -- more implicit
  coordination needed (avoiding blocking each other) but no structural
  hand-off requirement.
- **`counter_circuit_o_1order`**: a counter physically divides the kitchen,
  so items *must* be handed off (placed on one side, picked up from the
  other) -- a fundamentally less-likely-to-be-discovered-by-chance joint
  strategy than the other two layouts, which is exactly why cold-start PPO's
  random exploration never once found a complete successful sequence in
  10000 episodes there (the entropy-collapse failure mode), while
  `cramped_room`/`coordination_ring` learned smoothly from scratch. Final
  results: `cramped_room` 10.84, `coordination_ring` 9.87 soups/episode
  (cold start, smooth learning); `counter_circuit_o_1order` 0.00 cold start,
  ~7.7-7.8 after curriculum warm-start plus extensive extension (see
  `README.md` for the full chain).
