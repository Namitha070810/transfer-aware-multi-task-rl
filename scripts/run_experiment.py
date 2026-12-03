"""Run one scheduler x seed (Hydra). Skips runs that already finished.
PYTHONPATH=. python scripts/run_experiment.py scheduler=transfer_aware seed=0 experiment=main trainer.total_steps=200000
Writes to <out_root>/<experiment>/<scheduler>_s<seed>/: log.csv, log.parquet, metrics.csv, manifest.json, done.json
"""
import json
import os

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.analysis.metrics import run_metrics
from src.schedulers import build_scheduler
from src.training.multitask_trainer import MultiTaskTrainer, TrainerConfig
from src.transfer.online_estimator import OnlineTransfer, StaticTransfer
from src.utils.checkpoints import is_done, mark_done
from src.utils.manifest import write_manifest


def build_estimator(cfg: DictConfig, tasks: list[str]):
    kind = cfg.scheduler.estimator
    if kind == "none":
        return OnlineTransfer(len(tasks), cfg.scheduler.get("ema", 0.3)) if cfg.get("log_transfer", True) else None
    if kind == "online":
        return OnlineTransfer(len(tasks), cfg.scheduler.ema)
    if kind == "static":
        M = np.load(cfg.scheduler.static_matrix)
        saved = json.load(open(os.path.join(os.path.dirname(cfg.scheduler.static_matrix), "matrix_tasks.json")))
        idx = [saved.index(t) for t in tasks]          # reorder to this run's task order
        return StaticTransfer(M[np.ix_(idx, idx)])
    raise ValueError(f"unknown estimator {kind!r}")


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    out = f"{cfg.out_root}/{cfg.experiment}/{cfg.scheduler.label}_s{cfg.seed}"
    if is_done(out):
        print(f"skip (done): {out}")
        return
    os.makedirs(out, exist_ok=True)
    tasks = list(cfg.suite.tasks)
    write_manifest(f"{out}/manifest.json", OmegaConf.to_container(cfg, resolve=True))
    sched = build_scheduler(cfg.scheduler.name, len(tasks), **OmegaConf.to_container(cfg.scheduler.params))
    tr = MultiTaskTrainer(tasks, sched, TrainerConfig(**OmegaConf.to_container(cfg.trainer)), cfg.seed, out,
                          estimator=build_estimator(cfg, tasks),
                          difficulty_prior=OmegaConf.to_container(cfg.suite.difficulty_prior))
    log = tr.run(save_final=cfg.save_final)
    df = pd.read_csv(log)
    df.to_parquet(f"{out}/log.parquet", index=False)
    m = {"experiment": cfg.experiment, "scheduler": cfg.scheduler.label, "seed": cfg.seed, **run_metrics(df, tasks)}
    pd.DataFrame([m]).to_csv(f"{out}/metrics.csv", index=False)
    mark_done(out, {"scheduler": cfg.scheduler.label, "seed": cfg.seed})
    print(pd.Series({k: v for k, v in m.items() if not isinstance(v, str)}).round(4).to_string())


if __name__ == "__main__":
    main()
