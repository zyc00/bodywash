"""Configuration parsing, schedules, and JSONL/W&B metric logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from omegaconf import OmegaConf


def parse_cfg(default_cfg: str, argv: list[str] | None = None):
    """Merge YAML defaults, optional ``--config path.yaml``, and ``key=value`` overrides."""
    args = list(sys.argv[1:] if argv is None else argv)
    config_paths: list[str] = []
    dotlist: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--config", "-c"):
            if i + 1 >= len(args):
                raise ValueError(f"{args[i]} requires a YAML file path")
            config_paths.append(args[i + 1])
            i += 2
        elif args[i].startswith("--config="):
            config_paths.append(args[i].split("=", 1)[1])
            i += 1
        else:
            dotlist.append(args[i])
            i += 1

    cfg = OmegaConf.create(default_cfg)
    OmegaConf.set_struct(cfg, True)
    for path in config_paths:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))
    return cfg


def lr_schedule_multiplier(step: jax.Array, schedule: str, total_steps: int, min_ratio: float = 0.25, warmup_steps: int = 0) -> jax.Array:
    """Return scalar learning-rate multiplier for ``constant`` or ``cosine`` schedules."""
    step_f = step.astype(jnp.float32)
    mult = jnp.float32(1.0)
    if schedule == "cosine":
        t_frac = jnp.minimum(step_f / jnp.float32(max(total_steps - 1, 1)), jnp.float32(1.0))
        mult = jnp.float32(min_ratio) + jnp.float32(0.5 * (1.0 - min_ratio)) * (
            jnp.float32(1.0) + jnp.cos(jnp.float32(jnp.pi) * t_frac)
        )
    elif schedule != "constant":
        raise ValueError(f"Unsupported lr_schedule: {schedule!r} (use 'constant' or 'cosine')")
    if warmup_steps > 0:
        warm = jnp.minimum((step_f + jnp.float32(1.0)) / jnp.float32(warmup_steps), jnp.float32(1.0))
        mult = mult * warm
    return mult


def make_optax_baseline(name: str, lr: float, b2: float = 0.999, weight_decay: float = 1e-4, schedule: str = "constant", total_steps: int = 100, min_ratio: float = 0.25, warmup_steps: int = 0):
    """Build standard Optax SGD or AdamW baseline."""
    if name not in ("sgd", "adamw"):
        raise ValueError(f"Expected 'sgd' or 'adamw', got {name!r}")
    if schedule == "cosine":
        lr_fn = optax.warmup_cosine_decay_schedule(
            init_value=0.0 if warmup_steps > 0 else lr,
            peak_value=lr,
            warmup_steps=warmup_steps,
            decay_steps=max(total_steps, 1),
            end_value=lr * min_ratio,
        )
    elif warmup_steps > 0:
        lr_fn = optax.linear_schedule(0.0, lr, warmup_steps)
    else:
        lr_fn = lr
    return optax.sgd(lr_fn) if name == "sgd" else optax.adamw(lr_fn, b2=b2, weight_decay=weight_decay)


def start_run(cfg) -> Path:
    """Create ``<log.dir>/<log.project>/<run_name>`` and persist resolved ``config.json``."""
    name = cfg.log.run_name or "run"
    run_dir = Path(cfg.log.dir).expanduser() / cfg.log.project / name
    if jax.process_index() == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        config = OmegaConf.to_container(cfg, resolve=True)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(f"run_dir={run_dir}", flush=True)
    return run_dir


def log_metrics(step: int, metrics: dict, run_dir: Path, use_wandb: bool = False):
    clean = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
    if jax.process_index() == 0:
        print(f"step {step}", clean, flush=True)
        if use_wandb:
            import wandb

            wandb.log(clean, step=step)
        with open(run_dir / "logs.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **clean}) + "\n")
