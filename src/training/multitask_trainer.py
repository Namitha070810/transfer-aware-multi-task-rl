"""M4: shared-agent multi-task trainer driven by a scheduler.

One chunk = scheduler picks a task -> train `chunk_steps` env steps on it -> evaluate ALL tasks ->
update monitor and (optional) online transfer estimator -> log one row.
Also used for single-task runs and transfer pre-training/fine-tuning (FixedScheduler).
"""
import csv
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.agents.replay import EpisodeBuffer, MultiTaskReplay
from src.agents.sac import SACAgent, SACConfig
from src.envs.registry import TASKS, make_env, suite_pad_dim
from src.monitoring.monitor import TaskMonitor
from src.training.single_task import evaluate


@dataclass
class TrainerConfig:
    total_steps: int = 1_000_000
    chunk_steps: int = 10_000
    eval_episodes: int = 20
    utd: float = 1.0
    batch_size: int = 256
    start_steps: int = 1000          # uniform-random actions while global step < start_steps
    her_prob: float = 0.8
    replay_mode: str = "current"     # "current": trained task only; "mixed": all non-empty buffers equally; "weighted": see focus_share
    focus_share: float = 0.5         # "weighted" mode: share of each batch drawn from the task just trained
    buffer_episodes: int = 10_000    # per task
    monitor_window: int = 5
    difficulty_prior_weight: float = 0.3


class MultiTaskTrainer:
    def __init__(self, tasks: list[str], scheduler, cfg: TrainerConfig, seed: int, out_dir: str,
                 estimator=None, difficulty_prior: dict | None = None, agent: SACAgent | None = None,
                 log_name: str = "log.csv"):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        if cfg.replay_mode not in ("current", "mixed", "weighted"):
            raise ValueError(f"unknown replay_mode {cfg.replay_mode!r}")
        self.tasks, self.n, self.cfg, self.seed = tasks, len(tasks), cfg, seed
        self.scheduler, self.estimator = scheduler, estimator
        self.rng = np.random.default_rng(seed)
        self.sched_rng = np.random.default_rng(seed + 1)
        pad = suite_pad_dim(tasks)
        self.envs = [make_env(t, tasks, seed=seed) for t in tasks]
        self.eval_envs = [make_env(t, tasks, seed=10_000 + seed) for t in tasks]
        self.bufs = {}
        for i, (t, env) in enumerate(zip(tasks, self.envs)):
            T = env.base.spec.max_episode_steps
            use_her = TASKS[t].uses_her and cfg.her_prob > 0
            self.bufs[i] = EpisodeBuffer(
                min(cfg.total_steps // T + 10, cfg.buffer_episodes), T, pad, 3, env.action_space.shape[0],
                cfg.her_prob if use_her else 0.0,
                (lambda ag, dg, e=env: e.compute_reward(ag, dg, {})) if use_her else None)
        self.replay = MultiTaskReplay(self.bufs)
        self.agent = agent or SACAgent(SACConfig(obs_dim=pad, n_tasks=self.n))
        self.monitor = TaskMonitor(tasks, cfg.monitor_window, difficulty_prior, cfg.difficulty_prior_weight)
        self.total_steps = 0
        self.eval_seed = 10_000 * (seed + 1)

        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.fields = (["chunk", "step", "wall_s", "sched_s", "sps", "chosen", "chosen_task", "mean_success"]
                       + [f"success_{t}" for t in tasks] + [f"return_{t}" for t in tasks]
                       + [f"score_{t}" for t in tasks] + ["steps_on_task", "T_hat"])
        self.log_path = os.path.join(out_dir, log_name)
        self._f = open(self.log_path, "w", newline="")
        self._w = csv.DictWriter(self._f, self.fields)
        self._w.writeheader()
        self.t0 = time.time()
        self.last_metrics = {}

    # ---- one chunk of training on task k -----------------------------------
    def _train_chunk(self, k: int) -> int:
        env, buf, cfg = self.envs[k], self.bufs[k], self.cfg
        done_steps = 0
        while done_steps < cfg.chunk_steps:
            obs, _ = env.reset(seed=self.seed * 1_000_003 + self.total_steps)
            o, ag, acts, rews, terms = [obs["observation"]], [obs["achieved_goal"]], [], [], []
            dg, done = obs["desired_goal"], False
            while not done:
                a = (env.action_space.sample() if self.total_steps < cfg.start_steps
                     else self.agent.act(obs))
                obs, r, term, trunc, _ = env.step(a)
                o.append(obs["observation"]); ag.append(obs["achieved_goal"])
                acts.append(a); rews.append(r); terms.append(float(term))
                done = term or trunc
                self.total_steps += 1
                done_steps += 1
            buf.add_episode(np.array(o), np.array(ag), dg, np.array(acts), np.array(rews), np.array(terms))
            self.agent.update_normalizer(k, np.array(o), np.tile(dg, (len(o), 1)))
            self.agent.update_normalizer(k, np.array(o), np.array(ag))
            if self.total_steps >= cfg.start_steps:
                pool = [k] if cfg.replay_mode == "current" else [i for i in range(self.n) if self.bufs[i].size]
                for _ in range(int(round(cfg.utd * len(acts)))):
                    batch = (self.replay.sample_weighted(cfg.batch_size, k, self.rng, cfg.focus_share)
                             if cfg.replay_mode == "weighted"
                             else self.replay.sample(cfg.batch_size, pool, self.rng))
                    self.last_metrics = self.agent.update(batch)
        return done_steps

    def _evaluate_all(self) -> tuple[np.ndarray, np.ndarray]:
        res = [evaluate(self.agent, e, self.cfg.eval_episodes, self.eval_seed) for e in self.eval_envs]
        return np.array([r[0] for r in res]), np.array([r[1] for r in res])

    def _log(self, chosen: int, scores, succ, ret, sched_s: float, sps: float) -> dict:
        T = self.estimator.matrix() if self.estimator is not None else None
        row = {"chunk": self.monitor.chunk, "step": self.total_steps, "wall_s": round(time.time() - self.t0, 1),
               "sched_s": round(sched_s, 4), "sps": round(sps, 1), "chosen": chosen,
               "chosen_task": self.tasks[chosen] if chosen >= 0 else "init", "mean_success": float(succ.mean()),
               "steps_on_task": json.dumps(self.monitor.steps_on_task.tolist()),
               "T_hat": json.dumps(np.round(T, 4).tolist()) if T is not None else ""}
        for i, t in enumerate(self.tasks):
            row[f"success_{t}"], row[f"return_{t}"] = float(succ[i]), float(ret[i])
            row[f"score_{t}"] = float(scores[i]) if scores is not None else ""
        self._w.writerow(row)
        self._f.flush()
        return row

    def _seed_normalizers(self, episodes: int = 2) -> None:
        """Fit each task's observation normaliser on random-action episodes (not counted as training
        steps, not stored for learning) so the step-0 evaluation and a fine-tuned agent's new task
        are not fed un-normalised inputs. Done identically for every run."""
        for k, env in enumerate(self.envs):
            for e in range(episodes):
                obs, _ = env.reset(seed=10 ** 9 + self.seed * 100 + k * 10 + e)
                o, ag, dg, done = [obs["observation"]], [obs["achieved_goal"]], obs["desired_goal"], False
                while not done:
                    obs, _, term, trunc, _ = env.step(env.action_space.sample())
                    o.append(obs["observation"]); ag.append(obs["achieved_goal"])
                    done = term or trunc
                self.agent.update_normalizer(k, np.array(o), np.tile(dg, (len(o), 1)))
                self.agent.update_normalizer(k, np.array(o), np.array(ag))

    # ---- main loop ---------------------------------------------------------
    def run(self, save_final: bool = False) -> str:
        self._seed_normalizers()
        succ, ret = self._evaluate_all()
        self.monitor.record(succ, ret)
        self._log(-1, None, succ, ret, 0.0, 0.0)
        while self.total_steps < self.cfg.total_steps:
            t_s = time.time()
            transfer, counts = ((self.estimator.matrix(), self.estimator.counts())
                                if self.estimator is not None else (None, None))
            k = self.scheduler.select(self.monitor.snapshot(transfer, counts), self.sched_rng)
            sched_s = time.time() - t_s
            scores = np.array(self.scheduler.last_scores, dtype=float)
            before = self.monitor.latest_success
            t_c = time.time()
            steps = self._train_chunk(k)
            sps = steps / max(time.time() - t_c, 1e-9)
            succ, ret = self._evaluate_all()
            self.monitor.record(succ, ret, chosen=k, steps=steps)
            if self.estimator is not None:
                self.estimator.update(k, before, succ)
            self._log(k, scores, succ, ret, sched_s, sps)
        self._f.close()
        if save_final:
            self.agent.save(os.path.join(self.out_dir, "final.pt"))
        return self.log_path
