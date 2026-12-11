"""Every recipe must compose into a valid run config of the paper's federation size."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:  # the GR00T environment; Flower depends on tomli
    import tomli as tomllib

from decent_vla import recipes
from decent_vla.config import build_run_config, load_run_config

DEFAULTS = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())[
    "tool"
]["flwr"]["app"]["config"]


@pytest.fixture(autouse=True)
def site_workdir(tmp_path, monkeypatch):
    """Point the site work folder at a temporary folder."""
    monkeypatch.setenv(recipes.WORKDIR_ENV, str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    ("policy", "rounds", "batch_sizes"),
    [("pi05", 100, (32, 32)), ("smolvla", 160, (32, 64)), ("groot", 140, (16, 32))],
)
def test_full_recipes_use_eight_clients_and_the_paper_budgets(
    policy, rounds, batch_sizes
):
    """Check the client count, rounds, steps and batch sizes of each recipe."""
    for tuning, batch_size in zip(("fullft", "lora"), batch_sizes, strict=False):
        cfg = recipes.load_config({**DEFAULTS, "policy": policy, "tuning": tuning})

        assert (cfg.data.num_clients, cfg.fl.num_rounds, cfg.fl.local_steps) == (
            8,
            rounds,
            250,
        )
        assert cfg.data.batch_size == batch_size
        assert (cfg.backend.lora is not None) == (tuning == "lora")


def test_smoke_recipe_is_two_clients_two_rounds_twenty_steps():
    """Check the size of the smoke recipe."""
    cfg = recipes.load_config(
        {**DEFAULTS, "policy": "smolvla", "tuning": "lora", "smoke": True}
    )

    assert cfg.name == "smolvla_libero_lora_flwr_smoke"
    assert (cfg.data.num_clients, cfg.fl.num_rounds, cfg.fl.local_steps) == (2, 2, 20)


def test_run_config_overrides_replace_recipe_values():
    """Check that run-config values override the recipe's."""
    overrides = {
        "policy": "pi05",
        "num-clients": 3,
        "num-server-rounds": 5,
        "local-steps": 7,
        "batch-size": 4,
    }

    cfg = recipes.load_config({**DEFAULTS, **overrides, "num-workers": 0})

    assert (cfg.data.num_clients, cfg.fl.num_rounds, cfg.fl.local_steps) == (3, 5, 7)
    assert (cfg.data.batch_size, cfg.data.num_workers) == (4, 0)


def test_paths_resolve_against_the_site_work_folder(site_workdir):
    """Check that relative paths resolve against the site work folder."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "groot"})

    out = site_workdir / "outputs" / "groot_libero_fullft_flwr"
    assert Path(cfg.fl.output_dir) == out
    assert all(
        Path(path).parent == site_workdir / "data" / "groot-libero"
        for path in cfg.data.extra["dataset_paths"]
    )


def test_written_run_yaml_reloads_and_can_replace_the_recipe(site_workdir):
    """Check that the written run.yaml reloads as a config-path."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla", "algorithm": "fedprox"})
    run_yaml = Path(cfg.fl.output_dir) / "run.yaml"

    assert load_run_config(run_yaml).fl.strategy.mu == 0.01
    assert Path(cfg.backend.extra["train_config_path"]).is_file()

    raw = yaml.safe_load(run_yaml.read_text())
    raw["fl"]["num_rounds"] = 3
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))
    assert (
        recipes.load_config({**DEFAULTS, "config-path": "edited.yaml"}).fl.num_rounds
        == 3
    )


def test_training_config_of_a_run_yaml_resolves_against_the_site(site_workdir):
    """Check that a run.yaml's training config path resolves per site."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla"})
    raw = yaml.safe_load((Path(cfg.fl.output_dir) / "run.yaml").read_text())
    raw["backend"]["extra"]["train_config_path"] = "configs/train.yaml"
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))

    edited = recipes.load_config({**DEFAULTS, "config-path": "edited.yaml"})

    assert Path(edited.backend.extra["train_config_path"]) == (
        site_workdir / "configs" / "train.yaml"
    )


def test_held_out_task_list_of_a_run_yaml_resolves_against_the_site(site_workdir):
    """Check that a run.yaml's held-out list path resolves per site."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla"})
    raw = yaml.safe_load((Path(cfg.fl.output_dir) / "run.yaml").read_text())
    raw["data"]["held_out"] = "configs/held_out.json"
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))

    edited = recipes.load_config({**DEFAULTS, "config-path": "edited.yaml"})

    assert Path(edited.data.held_out) == site_workdir / "configs" / "held_out.json"


def test_evaluation_resolves_a_run_yaml_against_the_site(site_workdir):
    """Check that evaluate.py and export read a run YAML as training does."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla"})
    raw = yaml.safe_load((Path(cfg.fl.output_dir) / "run.yaml").read_text())
    raw["data"]["held_out"] = "configs/held_out.json"
    raw["backend"]["extra"]["train_config_path"] = "configs/train.yaml"
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))

    loaded = recipes.load_run_yaml(site_workdir / "edited.yaml")

    assert Path(loaded.data.held_out) == site_workdir / "configs" / "held_out.json"
    assert Path(loaded.backend.extra["train_config_path"]) == (
        site_workdir / "configs" / "train.yaml"
    )


def test_local_dataset_root_of_a_run_yaml_resolves_against_the_site(site_workdir):
    """Check that a run.yaml's dataset root resolves per site."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla"})
    raw = yaml.safe_load((Path(cfg.fl.output_dir) / "run.yaml").read_text())
    raw["data"].setdefault("extra", {})["root"] = "data/libero"
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))

    edited = recipes.load_config({**DEFAULTS, "config-path": "edited.yaml"})

    assert Path(edited.data.extra["root"]) == site_workdir / "data" / "libero"


def test_every_form_of_groot_dataset_path_resolves_against_the_site(site_workdir):
    """Check that every form of GR00T dataset path resolves per site."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "groot"})
    raw = yaml.safe_load((Path(cfg.fl.output_dir) / "run.yaml").read_text())
    del raw["data"]["extra"]["dataset_paths"]
    raw["data"]["repo_id"] = ["data/a", "data/b"]
    raw["data"]["extra"]["dataset_path"] = "data/c"
    raw["backend"]["extra"]["eval_dataset_paths"] = "data/a"
    (site_workdir / "edited.yaml").write_text(yaml.safe_dump(raw))

    edited = recipes.load_config({**DEFAULTS, "config-path": "edited.yaml"})

    data = site_workdir / "data"
    assert edited.data.repo_id == [str(data / "a"), str(data / "b")]
    assert edited.data.extra["dataset_path"] == str(data / "c")
    assert edited.backend.extra["eval_dataset_paths"] == str(data / "a")


def test_lerobot_repository_id_is_not_read_as_a_path():
    """Check that a LeRobot repository ID is not resolved as a path."""
    cfg = recipes.load_config({**DEFAULTS, "policy": "smolvla"})

    assert cfg.data.repo_id == "HuggingFaceVLA/libero"


@pytest.mark.parametrize(
    ("eval_block", "fl_extra", "message"),
    [
        ({"benchmark": {"suites": []}}, {}, "suites is empty"),
        ({"personalized": True}, {}, "needs fl.persist_client_state"),
        (
            {"personalized": True},
            {"persist_client_state": True, "min_clients": 1},
            "needs every client",
        ),
        ({"n_action_steps": 0}, {}, "n_action_steps=0"),
        ({"benchmark": {"suites": ["libero_spatil"]}}, {}, "unknown suites"),
        ({"benchmark": {"name": "calvin"}}, {}, "use 'libero'"),
    ],
)
def test_evaluation_that_cannot_produce_a_result_is_rejected(
    eval_block, fl_extra, message
):
    """Check that eval settings that yield no result raise."""
    raw = {
        "name": "run",
        "backend": {"name": "mock"},
        "data": {"num_clients": 2},
        "fl": {"num_rounds": 1, "local_steps": 1, **fl_extra},
        "eval": eval_block,
    }

    with pytest.raises(ValueError, match=message):
        build_run_config(raw, "test")


def test_suite_aliases_and_a_single_parameter_pattern_are_accepted():
    """Check that suite aliases and a single parameter pattern are accepted."""
    raw = {
        "name": "run",
        "backend": {"name": "mock", "trainable_params": "action_head.*"},
        "fl": {"num_rounds": 1, "local_steps": 1},
        "eval": {"benchmark": {"suites": ["goal", "libero_10"]}},
    }

    cfg = build_run_config(raw, "test")

    assert cfg.backend.trainable_params == ["action_head.*"]
    assert cfg.eval.benchmark.suites == ["goal", "libero_10"]


def test_personalized_evaluation_with_saved_client_state_is_accepted():
    """Check that personalized eval with persisted client state is accepted."""
    raw = {
        "name": "run",
        "backend": {"name": "mock"},
        "fl": {"num_rounds": 1, "local_steps": 1, "persist_client_state": True},
        "eval": {"personalized": True},
    }

    assert build_run_config(raw, "test").eval.personalized


def test_evaluation_needs_at_least_one_episode_per_task():
    """Check that zero episodes per task raises."""
    raw = {
        "name": "run",
        "backend": {"name": "mock"},
        "fl": {"num_rounds": 1, "local_steps": 1},
        "eval": {"n_episodes_per_task": 0},
    }

    with pytest.raises(ValueError, match="n_episodes_per_task=0"):
        build_run_config(raw, "test")


def test_unknown_policy_and_mock_lora_are_rejected():
    """Check that an unknown policy and LoRA on the mock policy raise."""
    with pytest.raises(ValueError, match="policy="):
        recipes.load_config({**DEFAULTS, "policy": "act"})
    with pytest.raises(ValueError, match="mock uses full tuning"):
        recipes.load_config({**DEFAULTS, "tuning": "lora"})
