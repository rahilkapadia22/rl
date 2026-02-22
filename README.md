# Simple RL Stick Platformer (PyTorch, CPU)

This folder contains a minimal reinforcement learning project:

- `stick_platformer_rl.py`: custom 2D platformer environment + DQN trainer.
- `requirements.txt`: Python dependency list.

## Environment summary

- Agent: stick figure (`S`) with position and velocity.
- Actions: `idle`, `left`, `right`, `jump`.
- Physics: gravity + jump impulse + platform landing.
- Map: longer level (`world_width=16.0`) with goal on a raised platform near the end.
- Hazards:
  - Random arrows that spawn from the right and move left.
  - Two random static obstacles spawned every episode.
- Goal: reach the goal post (`G`) on the raised platform.
- Training stability helpers:
  - Arrow spawn cooldown to avoid impossible bursts.
  - Arrows begin spawning after early startup movement and at lower density.
  - Difficulty curriculum (`--curriculum-episodes`) that ramps arrow spawn density.
  - Double DQN target update for reduced value overestimation.

## Reward function

At each step:

- `distance_reward = previous_distance_to_goal - new_distance_to_goal`
- `time_penalty = -0.01`
- `jump_penalty = -0.00001` when a jump is actually performed
- `step_reward = distance_reward + time_penalty + jump_penalty_if_jumped`
- `arrow_hit_penalty = -1.0` and episode ends if an arrow hits the agent
- `obstacle_hit_penalty = -1.0` and episode ends if an obstacle is hit
- `+1.0` extra reward on reaching the goal

This keeps the original progress-based reward while encouraging faster completion.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r rl/requirements.txt
```

If your default `python3` does not have `torch`, use your Conda Python directly:

```bash
/Users/rahilkapadia/anaconda3/bin/python -c "import torch; print(torch.__version__)"
```

Or use `uv` with that interpreter (and a writable cache in sandboxed environments):

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --python /Users/rahilkapadia/anaconda3/bin/python python -c "import torch; print(torch.__version__)"
```

## Train (CPU)

```bash
python rl/stick_platformer_rl.py --mode train --episodes 1200
```

Recommended stronger run:

```bash
python rl/stick_platformer_rl.py --mode train --episodes 1800 --curriculum-episodes 700 --epsilon-end 0.02 --eval-every 100 --eval-episodes 20 --best-model-path rl/stick_dqn_cpu_best.pt
```

This trains continuously, but also evaluates a greedy policy every `--eval-every` episodes and saves the best checkpoint separately.

Conda Python alternative:

```bash
/Users/rahilkapadia/anaconda3/bin/python rl/stick_platformer_rl.py --mode train --episodes 1200
```

`uv` alternative:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --python /Users/rahilkapadia/anaconda3/bin/python python rl/stick_platformer_rl.py --mode train --episodes 1200
```

Model is saved to:

`rl/stick_dqn_cpu.pt`

## Watch trained policy

```bash
python rl/stick_platformer_rl.py --mode watch --model-path rl/stick_dqn_cpu.pt
```

This opens a pygame window with 2D visuals (no ASCII).
The background is plain white and the stick figure is drawn smaller.

To watch the best checkpoint found during training:

```bash
python rl/stick_platformer_rl.py --mode watch --model-path rl/stick_dqn_cpu_best.pt
```
