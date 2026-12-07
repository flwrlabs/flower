"""Compose the run configuration of a policy, tuning mode and algorithm.

The ServerApp and every ClientApp call `load_config` with the same Flower run
config, so all of them build the same `RunConfig` without exchanging files.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from decent_vla.config import RunConfig, build_run_config

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
POLICIES = ("mock", "smolvla", "pi05", "groot")
FULL_ROUNDS = {"mock": 2, "pi05": 100, "smolvla": 160, "groot": 140}

# Sites keep datasets and outputs in different places, so relative paths are
# resolved against this per-site folder rather than against the run config.
WORKDIR_ENV = "DECENT_VLA_WORKDIR"


def workdir() -> Path:
    """Folder that relative data and output paths are resolved against."""
    return Path(os.environ.get(WORKDIR_ENV) or Path.cwd()).resolve()


def _site_path(path: str) -> str:
    """Absolute form of a data or output path on this site."""
    return str(path if os.path.isabs(path) else workdir() / path)


def _site_paths(value: str | list[str]) -> str | list[str]:
    """`_site_path` of one path, or of each path in a list."""
    if isinstance(value, str):
        return _site_path(value)
    return [_site_path(path) for path in value]


def train_pipeline(policy: str, tuning: str) -> dict[str, Any]:
    """LeRobot `TrainPipelineConfig` of a SmolVLA or pi0.5 recipe."""
    cfg: dict[str, Any] = {
        "policy": {
            "type": policy,
            "pretrained_path": f"lerobot/{policy}_base",
            "push_to_hub": False,
        },
        "dataset": {
            "repo_id": "HuggingFaceVLA/libero",
            "revision": "main",
            "video_backend": "pyav",
        },
    }
    if policy == "pi05":
        cfg["policy"].update(
            compile_model=False,
            gradient_checkpointing=True,
            empty_cameras=1,
            normalization_mapping={
                "ACTION": "MEAN_STD",
                "STATE": "MEAN_STD",
                "VISUAL": "IDENTITY",
            },
        )
        cameras = ["base_0_rgb", "left_wrist_0_rgb"]
    else:
        features: dict[str, Any] = {
            "observation.state": {"type": "STATE", "shape": [8]}
        }
        features.update(
            {
                f"observation.images.camera{i}": {
                    "type": "VISUAL",
                    "shape": [3, 256, 256],
                }
                for i in (1, 2, 3)
            }
        )
        cfg["policy"].update(
            input_features=features,
            output_features={"action": {"type": "ACTION", "shape": [7]}},
        )
        if tuning == "fullft":
            cfg["policy"].update(train_expert_only=False, freeze_vision_encoder=False)
        cameras = ["camera1", "camera2"]
    # LIBERO's agent-view and wrist cameras feed the policy's first two cameras.
    cfg["rename_map"] = {
        f"observation.images.{src}": f"observation.images.{dst}"
        for src, dst in zip(("image", "image2"), cameras, strict=False)
    }
    return cfg


def create_config(run_config: Mapping[str, Any]) -> dict[str, Any]:
    """Build the raw run configuration from the Flower run config.

    In the run config, 0 (or -1 for `num-workers`) and "" mean "use the
    recipe's value", because a Flower run config cannot hold `None`.
    """
    policy = str(run_config["policy"])
    tuning = str(run_config["tuning"])
    algorithm = str(run_config["algorithm"])
    smoke = bool(run_config["smoke"])
    seed = int(run_config["seed"])
    if policy not in POLICIES:
        raise ValueError(f"policy={policy!r}; choose one of {list(POLICIES)}")
    if tuning not in ("fullft", "lora"):
        raise ValueError(f"tuning={tuning!r}; choose 'fullft' or 'lora'")
    lora = tuning == "lora"
    if policy == "mock" and lora:
        raise ValueError("the CPU mock uses full tuning")

    name = "mock_fl" if policy == "mock" else f"{policy}_libero_{tuning}"
    name += (f"_{algorithm}" if algorithm != "fedavg" else "") + "_flwr"
    if smoke:
        name += "_smoke"
    small = smoke or policy == "mock"
    clients = int(run_config["num-clients"]) or (2 if small else 8)
    rounds = int(run_config["num-server-rounds"]) or (
        2 if smoke else FULL_ROUNDS[policy]
    )
    steps = int(run_config["local-steps"]) or (
        2 if policy == "mock" else 20 if smoke else 250
    )
    if min(clients, rounds, steps) < 1:
        raise ValueError("client, round and local-step counts must be positive")

    cfg: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "device": "cpu" if policy == "mock" else "auto",
        "backend": {
            "name": policy if policy in ("mock", "groot") else "lerobot",
            "optim": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0},
        },
        "data": {
            "batch_size": 8,
            "num_workers": 0,
            "num_clients": clients,
            "partitioning": "iid" if policy == "mock" else "task_round_robin",
            "seed": seed,
        },
        "fl": {
            "strategy": {"name": algorithm},
            "num_rounds": rounds,
            "local_steps": steps,
            "save_every_n_rounds": 1 if small else 10,
            "output_dir": str(run_config["output-dir"]) or f"outputs/{name}",
            "persist_client_state": bool(run_config["persist-client-state"]),
            # A client state holds the trainable weights and their optimizer
            # moments, so keep only the two newest per client.
            "client_state_keep": 2,
        },
    }
    backend, data = cfg["backend"], cfg["data"]
    if policy != "mock":
        backend["optim"].update(
            betas=[0.9, 0.95], scheduler="cosine", warmup_steps=1000, decay_steps=30000
        )
        backend["extra"] = {"dtype": "bfloat16"}
    if policy == "groot":
        _groot_recipe(cfg, lora, smoke, seed)
    elif policy in ("pi05", "smolvla"):
        _lerobot_recipe(cfg, policy, lora)
    if lora:
        backend["lora"] = {
            "r": 64,
            "alpha": 128,
            "dropout": 0.0,
            "target_modules": LORA_TARGETS,
        }
        if policy == "groot":
            backend["lora"].update(
                attach_to="action_head.model",
                target_modules=[
                    "to_q",
                    "to_k",
                    "to_v",
                    "to_out.0",
                    "ff.net.0.proj",
                    "ff.net.2",
                ],
            )
    if algorithm == "fedprox":
        # The VLA recipes sum the proximal term; the mock averages it per element.
        cfg["fl"]["strategy"].update(mu=0.01, extra={"normalize": policy == "mock"})
    elif algorithm == "fedadam":
        cfg["fl"]["strategy"].update(
            server_lr=0.001, server_betas=[0.9, 0.999], server_eps=0.001
        )
    if int(run_config["batch-size"]) > 0:
        data["batch_size"] = int(run_config["batch-size"])
    if int(run_config["num-workers"]) >= 0:
        data["num_workers"] = int(run_config["num-workers"])
    return cfg


def _groot_recipe(cfg: dict[str, Any], lora: bool, smoke: bool, seed: int) -> None:
    """GR00T N1.7: the vision-language backbone stays frozen in both tuning modes."""
    backend, data = cfg["backend"], cfg["data"]
    paths = [f"data/groot-libero/{suite}_no_noops_1.0.0_lerobot" for suite in SUITES]
    backend["pretrained_path"] = "nvidia/GR00T-N1.7-3B"
    backend["optim"].update(lr=1e-4, weight_decay=1e-5, decay_lr=1e-5)
    backend["extra"].update(
        embodiment_tag="LIBERO_PANDA",
        state_dropout_prob=0.2,
        gradient_checkpointing=True,
        eval_dataset_paths=paths,
        local_files_only=True,
        tune_llm=False,
        tune_visual=False,
        tune_projector=True,
        tune_diffusion_model=not lora,
        tune_vlln=not lora,
    )
    data.update(
        batch_size=32 if lora else 16,
        num_workers=16,
        extra={
            "video_backend": "pyav",
            "dataloader_mp_context": "spawn",
            "episode_sampling_rate": 1.0,
            "dataset_paths": paths,
        },
    )
    cfg["eval"] = {
        "benchmark": {"name": "libero", "suites": SUITES[:1] if smoke else SUITES},
        "n_episodes_per_task": 1 if smoke else 10,
        "seed": seed,
    }


def _lerobot_recipe(cfg: dict[str, Any], policy: str, lora: bool) -> None:
    """SmolVLA and pi0.5 through LeRobot, with the optimizer settings of each policy."""
    backend, data = cfg["backend"], cfg["data"]
    data["repo_id"] = "HuggingFaceVLA/libero"
    if policy == "pi05":
        backend["extra"].update(
            policy_type="pi05",
            pretrained_path="lerobot/pi05_base",
            tokenizer_local_repo="google/paligemma-3b-pt-224",
        )
        backend["optim"].update(
            lr=2.5e-4 if lora else 2.5e-5,
            weight_decay=0.01,
            decay_lr=2.5e-5 if lora else 2.5e-6,
        )
        data.update(
            batch_size=32,
            num_workers=4 if lora else 2,
            extra={"dataloader_mp_context": "forkserver", "prefetch_factor": 1},
        )
        return
    backend["optim"].update(lr=1e-4, eps=1e-8, weight_decay=1e-10, decay_lr=2.5e-5)
    if not lora:
        backend["optim"]["grad_clip_norm"] = 10
        data["extra"] = {"dataloader_mp_context": "spawn"}
    data.update(batch_size=64 if lora else 32, num_workers=8 if lora else 12)


def _write_once(path: Path, text: str) -> None:
    """Write `text` atomically; every app process of a run writes the same file."""
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_files(files: Mapping[Path, str]) -> None:
    """Write the files `prepare_config` staged."""
    for path, text in files.items():
        _write_once(path, text)


def load_config(run_config: Mapping[str, Any]) -> RunConfig:
    """Build the `RunConfig` of this run and write the files it names."""
    cfg, files = prepare_config(run_config)
    write_files(files)
    return cfg


def prepare_config(
    run_config: Mapping[str, Any],
) -> tuple[RunConfig, dict[Path, str]]:
    """Build the `RunConfig` of this run, as the ServerApp and each ClientApp see it.

    Also returns the files the run needs in its output folder, unwritten: the
    ServerApp writes them only once it knows that it may use the folder.

    `config-path` names a run YAML to use instead of a recipe; edit a copy of
    the `run.yaml` an earlier run wrote to change settings the run config
    does not expose.
    """
    files: dict[Path, str] = {}
    config_path = str(run_config["config-path"])
    if config_path:
        raw = yaml.safe_load((workdir() / config_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "fl" not in raw:
            raise ValueError(f"{config_path}: not a run YAML with an `fl` block")
    else:
        raw = create_config(run_config)
    resolve_site_paths(raw)
    out = Path(raw["fl"]["output_dir"])
    extra = raw["backend"]["extra"]
    # LeRobot reads its training config from a file, so each process writes its copy.
    if raw["backend"]["name"] == "lerobot" and not extra.get("train_config_path"):
        policy, tuning = str(run_config["policy"]), str(run_config["tuning"])
        pipeline = out / "train_pipeline.yaml"
        files[pipeline] = yaml.safe_dump(
            train_pipeline(policy, tuning), sort_keys=False
        )
        extra["train_config_path"] = str(pipeline)

    # `evaluate.py` and `config-path` read this file; the dump precedes
    # validation, which turns lists into tuples.
    files[out / "run.yaml"] = yaml.safe_dump(raw, sort_keys=False)
    return build_run_config(raw, config_path or "recipe"), files


def resolve_site_paths(raw: dict[str, Any]) -> None:
    """Resolve the local paths of a raw run configuration against the site.

    Training and evaluation both call this, so a run YAML names the same
    files in each. A path that is already absolute stays as it is.
    """
    raw["fl"]["output_dir"] = _site_path(raw["fl"].get("output_dir", "outputs/fl_run"))
    # The GR00T datasets are local folders, named relative to the site's work folder.
    extra = raw["backend"].setdefault("extra", {})
    data_extra = raw.setdefault("data", {}).setdefault("extra", {})
    # The same holds for a local copy of a LeRobot dataset (`root`). Each
    # setting may hold one path or a list of them.
    local_paths = [
        (data_extra, "dataset_paths"),
        (data_extra, "dataset_path"),
        (data_extra, "root"),
        (extra, "eval_dataset_paths"),
        (extra, "dataset_paths"),
    ]
    # GR00T reads `data.repo_id` as a folder too; for LeRobot it is a Hub id.
    if raw["backend"]["name"] == "groot":
        local_paths.append((raw["data"], "repo_id"))
    for holder, key in local_paths:
        if holder.get(key):
            holder[key] = _site_paths(holder[key])

    # A run YAML may name its own LeRobot training config and held-out task
    # list, relative to the site.
    if extra.get("train_config_path"):
        extra["train_config_path"] = _site_path(extra["train_config_path"])
    if raw["data"].get("held_out"):
        raw["data"]["held_out"] = _site_path(raw["data"]["held_out"])


def load_run_yaml(path: str | Path) -> RunConfig:
    """Load a run YAML for evaluation or export, resolving paths as training does."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "fl" not in raw:
        raise ValueError(f"{path}: not a run YAML with an `fl` block")
    resolve_site_paths(raw)
    return build_run_config(raw, str(path))
