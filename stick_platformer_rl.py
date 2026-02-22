#!/usr/bin/env python3
"""
Minimal stick-figure platformer + DQN training (CPU only).

Actions:
0 = idle
1 = move left
2 = move right
3 = jump
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Transition:
    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    done: bool


@dataclass
class Arrow:
    x: float
    y: float
    vx: float


@dataclass
class Obstacle:
    x: float
    width: float
    height: float


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def add(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool,
    ) -> None:
        self.buffer.append(
            Transition(
                state=state.clone(),
                action=action,
                reward=reward,
                next_state=next_state.clone(),
                done=done,
            )
        )

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states = torch.stack([t.state for t in batch]).to(device)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=device)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
        next_states = torch.stack([t.next_state for t in batch]).to(device)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=device)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class SimplePlatformerEnv:
    ACTIONS = ("idle", "left", "right", "jump")

    def __init__(self, max_steps: int = 250) -> None:
        self.world_width = 16.0
        self.max_steps = max_steps

        self.dt = 0.05
        self.gravity = -20.0
        self.move_speed = 3.6
        self.jump_speed = 7.0

        self.jump_cost = -0.00001
        self.goal_radius = 0.35
        self.goal_x = 15.0
        self.goal_y = 1.0
        self.hit_arrow_penalty = -0.6
        self.hit_obstacle_penalty = -0.6
        self.time_penalty = -0.01
        self.goal_reward = 1.0

        # (x_start, x_end, y_height)
        self.platforms: List[Tuple[float, float, float]] = [
            (0.0, self.world_width, 0.0),  # ground
            (13.2, 15.8, 1.0),  # raised platform near goal
        ]
        self.base_arrow_spawn_chance = 0.03
        self.arrow_speed_min = 4.0
        self.arrow_speed_max = 6.4
        self.max_arrows = 3
        self.arrow_spawn_heights = [0.35, 0.95, 1.35]
        self.arrow_spawn_cooldown_min = 8
        self.arrow_spawn_cooldown_max = 20
        self.obstacle_count = 2

        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = True
        self.steps = 0
        self.arrows: List[Arrow] = []
        self.obstacles: List[Obstacle] = []
        self.arrow_spawn_cooldown = 0
        self.difficulty = 1.0

    @property
    def state_dim(self) -> int:
        # Base kinematics + goal offset + nearest arrow + nearest obstacle features.
        return 12

    @property
    def action_dim(self) -> int:
        return len(self.ACTIONS)

    def action_name(self, action: int) -> str:
        return self.ACTIONS[action]

    def reset(self) -> torch.Tensor:
        self.x = 0.5
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = True
        self.steps = 0
        self.arrows = []
        self.obstacles = self._spawn_obstacles()
        self.arrow_spawn_cooldown = random.randint(
            self.arrow_spawn_cooldown_min,
            self.arrow_spawn_cooldown_max,
        )
        return self._state()

    def set_difficulty(self, value: float) -> None:
        self.difficulty = max(0.0, min(1.0, value))

    def _distance_to_goal(self) -> float:
        return math.sqrt((self.goal_x - self.x) ** 2 + (self.goal_y - self.y) ** 2)

    def _state(self) -> torch.Tensor:
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        arrow_dx, arrow_dy, arrow_vx = self._nearest_arrow_features()
        obstacle_dx, obstacle_h = self._nearest_obstacle_features()
        return torch.tensor(
            [
                self.x / self.world_width,
                self.y / 2.5,
                self.vx / self.move_speed,
                self.vy / self.jump_speed,
                dx / self.world_width,
                dy / 2.5,
                1.0 if self.on_ground else 0.0,
                arrow_dx,
                arrow_dy,
                arrow_vx,
                obstacle_dx,
                obstacle_h,
            ],
            dtype=torch.float32,
        )

    def _spawn_obstacles(self) -> List[Obstacle]:
        obstacles: List[Obstacle] = []
        max_attempts = 200
        attempts = 0
        start_buffer = 2.0
        goal_buffer = 2.2
        goal_platform_start = self.platforms[1][0] if len(self.platforms) > 1 else self.goal_x - 1.8

        while len(obstacles) < self.obstacle_count and attempts < max_attempts:
            attempts += 1
            width = random.uniform(0.45, 0.8)
            height = random.uniform(0.32, 0.62)
            x = random.uniform(start_buffer, self.world_width - goal_buffer)

            x0 = x - width / 2.0
            x1 = x + width / 2.0
            too_close_to_goal_platform = x1 >= goal_platform_start - 0.15
            overlaps_existing = any(abs(existing.x - x) < 1.0 for existing in obstacles)
            if too_close_to_goal_platform or overlaps_existing:
                continue

            obstacles.append(Obstacle(x=x, width=width, height=height))

        while len(obstacles) < self.obstacle_count:
            # Deterministic fallback to always provide two obstacles.
            idx = len(obstacles)
            fallback_x = 5.0 + idx * 2.4
            obstacles.append(Obstacle(x=fallback_x, width=0.6, height=0.42))
        return obstacles

    def _nearest_arrow_features(self) -> Tuple[float, float, float]:
        if not self.arrows:
            return 1.0, 0.0, 0.0

        agent_y_center = self.y + 0.45
        ahead_arrows = [arrow for arrow in self.arrows if arrow.x >= self.x - 0.2]
        if not ahead_arrows:
            return 1.0, 0.0, 0.0
        nearest = min(
            ahead_arrows,
            key=lambda arrow: (arrow.x - self.x) ** 2 + (arrow.y - agent_y_center) ** 2,
        )
        dx = (nearest.x - self.x) / self.world_width
        dy = (nearest.y - agent_y_center) / 2.5
        vx = nearest.vx / self.arrow_speed_max
        return dx, dy, vx

    def _nearest_obstacle_features(self) -> Tuple[float, float]:
        if not self.obstacles:
            return 1.0, 0.0

        ahead_obstacles = [
            obstacle
            for obstacle in self.obstacles
            if obstacle.x + obstacle.width / 2.0 >= self.x - 0.1
        ]
        if not ahead_obstacles:
            return 1.0, 0.0
        nearest = min(ahead_obstacles, key=lambda obstacle: obstacle.x - self.x)
        dx = (nearest.x - self.x) / self.world_width
        h = nearest.height / 1.2
        return dx, h

    def _update_arrows(self) -> None:
        updated: List[Arrow] = []
        for arrow in self.arrows:
            arrow.x += arrow.vx * self.dt
            if arrow.x >= -0.8:
                updated.append(arrow)
        self.arrows = updated

        if self.x < 2.5:
            return

        if self.arrow_spawn_cooldown > 0:
            self.arrow_spawn_cooldown -= 1
            return

        effective_spawn = self.base_arrow_spawn_chance * self.difficulty
        should_spawn = len(self.arrows) < self.max_arrows and random.random() < effective_spawn
        if should_spawn:
            height = random.choice(self.arrow_spawn_heights)
            speed = -random.uniform(self.arrow_speed_min, self.arrow_speed_max)
            self.arrows.append(Arrow(x=self.world_width + 0.7, y=height, vx=speed))
            self.arrow_spawn_cooldown = random.randint(
                self.arrow_spawn_cooldown_min,
                self.arrow_spawn_cooldown_max,
            )

    def _hit_by_arrow(self) -> bool:
        body_x = self.x
        body_y = self.y + 0.45
        for arrow in self.arrows:
            if abs(arrow.x - body_x) < 0.26 and abs(arrow.y - body_y) < 0.44:
                return True
        return False

    def _hit_obstacle(self) -> bool:
        body_left = self.x - 0.12
        body_right = self.x + 0.12
        body_bottom = self.y
        body_top = self.y + 0.78

        for obstacle in self.obstacles:
            obs_left = obstacle.x - obstacle.width / 2.0
            obs_right = obstacle.x + obstacle.width / 2.0
            obs_bottom = 0.0
            obs_top = obstacle.height
            overlap_x = body_right >= obs_left and body_left <= obs_right
            overlap_y = body_top >= obs_bottom and body_bottom <= obs_top
            if overlap_x and overlap_y:
                return True
        return False

    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, dict]:
        self.steps += 1
        prev_dist = self._distance_to_goal()

        if action == 1:
            self.vx = -self.move_speed
        elif action == 2:
            self.vx = self.move_speed
        else:
            self.vx = 0.0

        jumped = False
        if action == 3 and self.on_ground:
            self.vy = self.jump_speed
            self.on_ground = False
            jumped = True

        old_x = self.x
        old_y = self.y

        self.vy += self.gravity * self.dt
        new_x = max(0.0, min(self.world_width, old_x + self.vx * self.dt))
        new_y = old_y + self.vy * self.dt

        landed = False
        landing_y = -float("inf")

        # Landing collision from above.
        for x0, x1, py in self.platforms:
            if x0 <= new_x <= x1 and old_y >= py and new_y <= py and self.vy <= 0.0:
                if py > landing_y:
                    landing_y = py
                    landed = True

        if landed:
            new_y = landing_y
            self.vy = 0.0
            self.on_ground = True
        else:
            self.on_ground = False

        self.x = new_x
        self.y = new_y
        self._update_arrows()

        new_dist = self._distance_to_goal()
        distance_reward = prev_dist - new_dist
        reward = distance_reward + self.time_penalty
        if jumped:
            reward += self.jump_cost

        hit_by_arrow = self._hit_by_arrow()
        hit_obstacle = self._hit_obstacle()
        reached_goal = new_dist <= self.goal_radius
        done = False
        if hit_by_arrow:
            reward += self.hit_arrow_penalty
            done = True
        elif hit_obstacle:
            reward += self.hit_obstacle_penalty
            done = True
        elif reached_goal:
            reward += self.goal_reward
            done = True
        elif self.steps >= self.max_steps:
            done = True

        info = {
            "distance_to_goal": new_dist,
            "distance_reward": distance_reward,
            "time_penalty": self.time_penalty,
            "jumped": jumped,
            "reached_goal": reached_goal,
            "hit_by_arrow": hit_by_arrow,
            "hit_obstacle": hit_obstacle,
            "arrow_count": len(self.arrows),
            "obstacle_count": len(self.obstacles),
        }
        return self._state(), reward, done, info

    def ascii_render(self, width: int = 70, height: int = 16) -> str:
        max_y = 2.6
        grid = [[" " for _ in range(width)] for _ in range(height)]

        def to_col(x: float) -> int:
            return max(0, min(width - 1, int(round((x / self.world_width) * (width - 1)))))

        def to_row(y: float) -> int:
            clipped = max(0.0, min(max_y, y))
            # row 0 is top of terminal, so invert y-axis
            return height - 1 - int(round((clipped / max_y) * (height - 1)))

        for x0, x1, py in self.platforms:
            row = to_row(py)
            c0 = to_col(x0)
            c1 = to_col(x1)
            for c in range(c0, c1 + 1):
                grid[row][c] = "="

        goal_col = to_col(self.goal_x)
        goal_row = to_row(self.goal_y)
        grid[goal_row][goal_col] = "G"

        agent_col = to_col(self.x)
        agent_row = to_row(self.y)
        grid[agent_row][agent_col] = "S"

        return "\n".join("".join(row) for row in grid)


class DQN(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def epsilon_by_step(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return eps_end
    frac = step / max(1, decay_steps)
    return eps_start + frac * (eps_end - eps_start)


def choose_action(
    q_net: DQN,
    state: torch.Tensor,
    epsilon: float,
    action_dim: int,
    device: torch.device,
) -> int:
    if random.random() < epsilon:
        return random.randrange(action_dim)
    with torch.no_grad():
        q_values = q_net(state.unsqueeze(0).to(device))
        return int(torch.argmax(q_values, dim=1).item())


def optimize_dqn(
    q_net: DQN,
    target_net: DQN,
    optimizer: optim.Optimizer,
    buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
) -> float:
    states, actions, rewards, next_states, dones = buffer.sample(batch_size, device=device)

    q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # Double DQN: select action with online net, evaluate with target net.
        next_actions = q_net(next_states).argmax(dim=1, keepdim=True)
        next_q_values = target_net(next_states).gather(1, next_actions).squeeze(1)
        targets = rewards + gamma * (1.0 - dones) * next_q_values

    loss = nn.functional.smooth_l1_loss(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.item())


def evaluate_policy(
    q_net: DQN,
    episodes: int,
    max_steps: int,
    device: torch.device,
) -> Tuple[float, float]:
    if episodes <= 0:
        return float("nan"), float("nan")

    eval_env = SimplePlatformerEnv(max_steps=max_steps)
    eval_env.set_difficulty(1.0)
    success = 0
    total_reward = 0.0

    for _ in range(episodes):
        state = eval_env.reset()
        episode_reward = 0.0
        done = False
        last_info = {"reached_goal": False}
        for _ in range(max_steps):
            with torch.no_grad():
                action = int(torch.argmax(q_net(state.unsqueeze(0).to(device)), dim=1).item())
            state, reward, done, info = eval_env.step(action)
            episode_reward += reward
            last_info = info
            if done:
                break

        total_reward += episode_reward
        success += 1 if bool(last_info["reached_goal"]) else 0

    return total_reward / episodes, success / episodes


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cpu")

    env = SimplePlatformerEnv(max_steps=args.max_steps)
    q_net = DQN(env.state_dim, env.action_dim).to(device)
    target_net = DQN(env.state_dim, env.action_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=args.lr)
    buffer = ReplayBuffer(capacity=args.buffer_size)

    global_step = 0
    losses: Deque[float] = deque(maxlen=200)
    reward_window: Deque[float] = deque(maxlen=100)
    success_window: Deque[float] = deque(maxlen=100)
    best_eval_success = -1.0

    for episode in range(1, args.episodes + 1):
        difficulty = min(1.0, episode / max(1, args.curriculum_episodes))
        env.set_difficulty(difficulty)
        state = env.reset()
        episode_reward = 0.0
        reached_goal = False

        for _ in range(args.max_steps):
            epsilon = epsilon_by_step(
                step=global_step,
                eps_start=args.epsilon_start,
                eps_end=args.epsilon_end,
                decay_steps=args.epsilon_decay_steps,
            )
            action = choose_action(
                q_net=q_net,
                state=state,
                epsilon=epsilon,
                action_dim=env.action_dim,
                device=device,
            )

            next_state, reward, done, info = env.step(action)
            buffer.add(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward
            global_step += 1

            if len(buffer) >= args.batch_size and global_step >= args.learning_starts:
                loss = optimize_dqn(
                    q_net=q_net,
                    target_net=target_net,
                    optimizer=optimizer,
                    buffer=buffer,
                    batch_size=args.batch_size,
                    gamma=args.gamma,
                    device=device,
                )
                losses.append(loss)

            if global_step % args.target_update_steps == 0:
                target_net.load_state_dict(q_net.state_dict())

            if done:
                reached_goal = bool(info["reached_goal"])
                break

        reward_window.append(episode_reward)
        success_window.append(1.0 if reached_goal else 0.0)

        if episode == 1 or episode % args.print_every == 0:
            avg_reward = sum(reward_window) / max(1, len(reward_window))
            success_rate = sum(success_window) / max(1, len(success_window))
            avg_loss = (sum(losses) / len(losses)) if losses else float("nan")
            print(
                f"episode={episode:4d} "
                f"avg_reward_100={avg_reward:+.4f} "
                f"success_rate_100={success_rate:.2%} "
                f"difficulty={difficulty:.2f} "
                f"epsilon={epsilon:.3f} "
                f"avg_loss={avg_loss:.6f}"
            )

        if args.eval_every > 0 and episode % args.eval_every == 0:
            eval_reward, eval_success = evaluate_policy(
                q_net=q_net,
                episodes=args.eval_episodes,
                max_steps=args.max_steps,
                device=device,
            )
            print(
                f"eval episode={episode:4d} "
                f"reward={eval_reward:+.4f} "
                f"success={eval_success:.2%}"
            )

            if eval_success > best_eval_success:
                best_eval_success = eval_success
                best_model_path = Path(args.best_model_path)
                best_model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": q_net.state_dict(),
                        "state_dim": env.state_dim,
                        "action_dim": env.action_dim,
                        "args": vars(args),
                        "best_eval_success": best_eval_success,
                        "saved_at_episode": episode,
                    },
                    best_model_path,
                )
                print(
                    f"saved_best_model={best_model_path} "
                    f"at_episode={episode} eval_success={best_eval_success:.2%}"
                )

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": q_net.state_dict(),
            "state_dim": env.state_dim,
            "action_dim": env.action_dim,
            "args": vars(args),
        },
        model_path,
    )
    print(f"saved_model={model_path}")


class PygameRenderer:
    def __init__(self, env: SimplePlatformerEnv, width: int, height: int, fps: int) -> None:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame
        except ImportError as exc:
            raise RuntimeError(
                "pygame is required for visual mode. Install with `pip install pygame`."
            ) from exc

        self.pygame = pygame
        self.env = env
        self.width = width
        self.height = height
        self.fps = fps

        pygame.init()
        pygame.display.set_caption("Stick RL Platformer")
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Avenir Next", 22)
        self.small_font = pygame.font.SysFont("Avenir Next", 18)

        self.left_pad = 52
        self.right_pad = 52
        self.ground_y_px = self.height - 88
        self.scale_x = (self.width - self.left_pad - self.right_pad) / self.env.world_width
        self.scale_y = 185

    def close(self) -> None:
        self.pygame.quit()

    def tick(self) -> None:
        self.clock.tick(self.fps)

    def world_to_px(self, x: float, y: float) -> Tuple[int, int]:
        px = int(self.left_pad + x * self.scale_x)
        py = int(self.ground_y_px - y * self.scale_y)
        return px, py

    def _draw_background(self) -> None:
        self.screen.fill((255, 255, 255))
        self.pygame.draw.rect(
            self.screen,
            (242, 242, 242),
            (0, self.ground_y_px, self.width, self.height - self.ground_y_px),
        )
        self.pygame.draw.rect(self.screen, (214, 214, 214), (0, self.ground_y_px - 8, self.width, 8))

    def _draw_platforms(self) -> None:
        for x0, x1, py in self.env.platforms:
            p0x, p0y = self.world_to_px(x0, py)
            p1x, _ = self.world_to_px(x1, py)
            width = max(4, p1x - p0x)
            top = p0y - 10
            self.pygame.draw.rect(self.screen, (172, 138, 88), (p0x, top, width, 14), border_radius=4)
            self.pygame.draw.rect(self.screen, (107, 79, 54), (p0x, top + 11, width, 6), border_radius=3)

    def _draw_goal(self) -> None:
        gx, gy = self.world_to_px(self.env.goal_x, self.env.goal_y)
        base_x, base_y = self.world_to_px(self.env.goal_x - 0.18, self.env.goal_y - 0.02)
        self.pygame.draw.rect(self.screen, (110, 110, 110), (base_x, base_y, 34, 8), border_radius=3)
        self.pygame.draw.line(self.screen, (90, 90, 90), (gx, gy + 6), (gx, gy - 70), 4)
        flag_points = [(gx + 2, gy - 67), (gx + 54, gy - 50), (gx + 2, gy - 34)]
        self.pygame.draw.polygon(self.screen, (230, 68, 74), flag_points)

    def _draw_arrows(self) -> None:
        for arrow in self.env.arrows:
            ax, ay = self.world_to_px(arrow.x, arrow.y)
            shaft = self.pygame.Rect(ax - 18, ay - 3, 24, 6)
            self.pygame.draw.rect(self.screen, (198, 141, 81), shaft, border_radius=2)
            tip = [(ax - 22, ay), (ax - 10, ay - 8), (ax - 10, ay + 8)]
            self.pygame.draw.polygon(self.screen, (212, 69, 58), tip)
            tail = [(ax + 8, ay), (ax + 16, ay - 7), (ax + 16, ay + 7)]
            self.pygame.draw.polygon(self.screen, (219, 218, 188), tail)

    def _draw_obstacles(self) -> None:
        for obstacle in self.env.obstacles:
            left = obstacle.x - obstacle.width / 2.0
            px, py_top = self.world_to_px(left, obstacle.height)
            w = max(6, int(obstacle.width * self.scale_x))
            _, py_base = self.world_to_px(left, 0.0)
            h = max(8, py_base - py_top)
            self.pygame.draw.rect(self.screen, (135, 135, 135), (px, py_top, w, h), border_radius=3)
            self.pygame.draw.rect(self.screen, (95, 95, 95), (px, py_top, w, h), width=2, border_radius=3)

    def _draw_stick_figure(self) -> None:
        sx, sy = self.world_to_px(self.env.x, self.env.y)
        head_center = (sx, sy - 24)
        body_top = (sx, sy - 14)
        body_bottom = (sx, sy + 11)
        arm_left = (sx - 11, sy - 3)
        arm_right = (sx + 11, sy - 3)
        leg_left = (sx - 8, sy + 24)
        leg_right = (sx + 8, sy + 24)

        self.pygame.draw.circle(self.screen, (247, 221, 195), head_center, 7)
        self.pygame.draw.circle(self.screen, (39, 43, 52), head_center, 7, 2)
        self.pygame.draw.line(self.screen, (31, 41, 56), body_top, body_bottom, 3)
        self.pygame.draw.line(self.screen, (31, 41, 56), (sx, sy - 1), arm_left, 2)
        self.pygame.draw.line(self.screen, (31, 41, 56), (sx, sy - 1), arm_right, 2)
        self.pygame.draw.line(self.screen, (31, 41, 56), body_bottom, leg_left, 2)
        self.pygame.draw.line(self.screen, (31, 41, 56), body_bottom, leg_right, 2)

    def _draw_hud(
        self,
        episode: int,
        step_idx: int,
        action_name: str,
        reward: float,
        total_reward: float,
        info: dict,
    ) -> None:
        panel = self.pygame.Rect(14, 14, 425, 130)
        self.pygame.draw.rect(self.screen, (18, 24, 33), panel, border_radius=10)
        self.pygame.draw.rect(self.screen, (61, 76, 98), panel, width=2, border_radius=10)

        text_lines = [
            f"Episode {episode}  Step {step_idx}",
            f"Action: {action_name}",
            f"Reward: {reward:+.4f}   Total: {total_reward:+.3f}",
            f"Dist->goal: {info['distance_to_goal']:.3f}   Arrows: {info['arrow_count']}",
        ]
        y = 24
        for idx, line in enumerate(text_lines):
            font = self.font if idx <= 1 else self.small_font
            surf = font.render(line, True, (228, 234, 240))
            self.screen.blit(surf, (26, y))
            y += 30

    def render(
        self,
        episode: int,
        step_idx: int,
        action_name: str,
        reward: float,
        total_reward: float,
        info: dict,
    ) -> None:
        self._draw_background()
        self._draw_platforms()
        self._draw_goal()
        self._draw_obstacles()
        self._draw_arrows()
        self._draw_stick_figure()
        self._draw_hud(episode, step_idx, action_name, reward, total_reward, info)
        self.pygame.display.flip()


def watch(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    env = SimplePlatformerEnv(max_steps=args.max_steps)
    q_net = DQN(env.state_dim, env.action_dim).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        q_net.load_state_dict(checkpoint["model_state_dict"])
    else:
        q_net.load_state_dict(checkpoint)
    q_net.eval()

    fps = args.watch_fps if args.watch_delay <= 0 else max(1, int(round(1.0 / args.watch_delay)))
    renderer = PygameRenderer(env=env, width=args.render_width, height=args.render_height, fps=fps)

    for episode in range(1, args.watch_episodes + 1):
        state = env.reset()
        total_reward = 0.0

        for step_idx in range(1, args.max_steps + 1):
            for event in renderer.pygame.event.get():
                if event.type == renderer.pygame.QUIT:
                    renderer.close()
                    return

            with torch.no_grad():
                action = int(torch.argmax(q_net(state.unsqueeze(0).to(device)), dim=1).item())
            state, reward, done, info = env.step(action)
            total_reward += reward

            renderer.render(
                episode=episode,
                step_idx=step_idx,
                action_name=env.action_name(action),
                reward=reward,
                total_reward=total_reward,
                info=info,
            )
            renderer.tick()

            if done:
                print(
                    f"watch episode={episode} reached_goal={info['reached_goal']} "
                    f"hit_by_arrow={info['hit_by_arrow']} steps={step_idx} "
                    f"hit_obstacle={info['hit_obstacle']} total_reward={total_reward:+.3f}"
                )
                time.sleep(0.5)
                break

    renderer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or watch a simple RL platformer on CPU.")
    parser.add_argument("--mode", choices=("train", "watch"), default="train")
    parser.add_argument("--model-path", default="rl/stick_dqn_cpu.pt")

    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--max-steps", type=int, default=380)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=2000)
    parser.add_argument("--target-update-steps", type=int, default=300)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--epsilon-decay-steps", type=int, default=80_000)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curriculum-episodes", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--best-model-path", default="rl/stick_dqn_cpu_best.pt")

    parser.add_argument("--watch-episodes", type=int, default=3)
    parser.add_argument("--watch-delay", type=float, default=0.07)
    parser.add_argument("--watch-fps", type=int, default=60)
    parser.add_argument("--render-width", type=int, default=1180)
    parser.add_argument("--render-height", type=int, default=680)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "train":
        train(args)
    else:
        watch(args)


if __name__ == "__main__":
    main()
