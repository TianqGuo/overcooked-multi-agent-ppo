# Problem Specification: Multi-Agent Overcooked

Technical specification for the task this project solves -- environment,
reward structure, action/observation spaces, and the design constraints the
implementation is built against. See `README.md` for setup/results and
`IMPLEMENTATION_NOTES.md` for a code walkthrough.

## Overview

Two agents ("chefs") share a kitchen and must collaborate to cook onion
soups: put 3 onions into a pot, start cooking, wait for the soup to finish,
plate it, and deliver it to the serving area. The goal is to maximize the
number of soups delivered within a fixed-length episode, across three
kitchen layouts of increasing difficulty. Layouts range from ones solvable
largely by either agent acting alone to ones that require genuine
coordination (handing items across a physical divider) to solve at all.

**Target: a mean soup delivery count of >=7 per episode, on all three
layouts, using a single approach** -- one algorithm, one reward-shaping
function (if used), and one fixed set of hyperparameters across all three
layouts. The number of training episodes is explicitly *not* considered a
hyperparameter for this purpose and may vary per layout. This is a
deliberate constraint: a fixed configuration that works across layouts is a
much stronger and more reproducible result than a per-layout-tuned one. A
separate agent is still trained per layout -- the constraint is on the
method, not on producing one universal agent.

Layouts vary in how much they benefit from explicit coordination: some are
close to solvable by two independently-acting agents, others are only
solvable via real collaboration. A solution intended to work across all
three layouts should be expected to require an explicit multi-agent
approach, and should be evaluated with multi-agent-specific metrics (event
counts, coordination behavior), not just aggregate reward.

## Environment and Task

Each successfully delivered soup yields +20 reward. A soup cooked with fewer
than 3 onions, dropped on the ground, or served on the wrong tile yields no
reward and costs time. Episodes are truncated to a fixed 400-timestep
horizon with no early termination condition -- the horizon must not be
modified. The three required layouts are `cramped_room`, `coordination_ring`,
and `counter_circuit_o_1order` (from Carroll et al., "On the Utility of
Learning about Humans for Human-AI Coordination", NeurIPS 2019, which
introduced the Overcooked-AI environment).

## State Space

Fully observable MDP -- both agents see the full state. Observations are a
96-element vector per agent, player-centric (i.e. agent 0's and agent 1's
observations describe the same underlying state from each one's own point
of view):

```
[player i features, other player features, player i dist to other player, player i position]
```

`player i features` (length 46) includes: one-hot facing direction (4);
one-hot held object among onion/soup/dish/tomato (4, all zero if nothing
held); (dx, dy) to the closest onion/tomato/dish/soup, zero if currently
held (8); ingredient counts in the closest soup (2); (dx, dy) to the closest
serving area / empty counter (4); for each of up to 2 closest pots --
existence flag, empty/full/cooking/ready flags, onion/tomato counts,
remaining cook time, and (dx, dy) to the pot (a combined 20 across both
pots); and a wall-adjacency flag per direction (4). `other player features`
is the same 46-length block computed for the other agent. The remaining 4
elements are the (dx, dy) vector to the other player and this player's own
(x, y) position. Layouts in this project have no tomatoes and disabled
counter-placement, so those sub-fields are always zero; single-pot layouts
zero out the second pot's block.

## Action Space

Discrete, 6 actions: up, down, left, right, stay, and "interact" -- a
contextual action determined by what tile the agent is facing (e.g. placing
an onion when facing a counter, starting cooking when facing a pot). Each
layout has one or more onion and dish dispensers providing an unlimited
supply of each.

## Reward Realignment (critical correctness note)

Upon episode reset, agents are randomly assigned to one of the two starting
positions/seats (`env.agent_idx`). The environment's own observation
(`both_agent_obs`) is already reordered to match this assignment -- but
**anything else pulled from the environment that is not part of that
observation (including the `info` dict, e.g. `shaped_r_by_agent`) is not
automatically reordered.** Any such value used for training must be
manually realigned the same way, or credit gets assigned to the wrong agent
roughly half the time, which silently cripples learning without raising any
error.

## Design Constraints

The implementation is expected to learn purely through reinforcement
learning from environment interaction -- no bootstrapping from any external
source of behavior:

- No warm-starting, initializing, or pre-training a policy/value network
  from a scripted, heuristic, or planning-based agent (e.g. a greedy
  hand-coded agent or a motion-planner-based agent).
- No behavioral cloning, imitation learning, DAgger, or other supervised
  learning on demonstration trajectories to initialize or train a network.
- No loading pre-trained weights from any model not trained from scratch
  within this project.
- No scripted/planner-based/hand-coded teammate during training -- both
  agents must be learned via RL.

Explicitly permitted: the environment's built-in observation features; the
default shaped rewards or a custom reward-shaping scheme; standard network
weight initialization schemes (Xavier, He, orthogonal, etc.); and curriculum
learning, provided every stage of the curriculum is itself learned through
RL rather than initialized from a heuristic or demonstration-trained policy.

## Evaluation Requirements

- A graph showing soups delivered across all three layouts during training
  (a combined plot with a moving average per layout is sufficient).
- A graph showing trained-agent performance on each layout over at least
  100 consecutive episodes (a bar graph is an acceptable substitute if the
  result is a flat line, e.g. from a fully deterministic policy/environment
  combination).
- At least two additional graphs on metrics chosen to be meaningful for the
  project's specific hypothesis/goal (e.g. dish pickups, dropped dishes,
  onion pickups -- built into the environment's end-of-episode info dict).
- An ablation study isolating which components of the approach actually
  contribute to the result is a natural way to substantiate design choices
  empirically.

## Related Directions (not required, background context)

Possible strategies for this class of problem, for reference: reward
shaping specifically for multi-agent credit assignment and coordination;
asynchronous methods (Mnih et al. 2016); centralized-training/decentralized-
execution (Lowe et al. 2017; Foerster et al. 2017); value factorization
(Rashid et al. 2020); curriculum learning; communication protocols
(Foerster et al. 2016); improved multi-agent credit assignment (Foerster et
al. 2017; Zhou et al. 2020); improved multi-agent exploration (Iqbal and Sha
2019; Wang et al. 2019); and inductive biases suited to multi-agent
complexity, e.g. graph neural networks (Battaglia et al. 2018;
Naderializadeh et al. 2020).
