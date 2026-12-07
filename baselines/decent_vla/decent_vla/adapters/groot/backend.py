"""Training adapter for NVIDIA Isaac-GR00T N1.7.

Drives the ``Gr00tN1d7`` model (Cosmos-Reason2-2B / Qwen3-VL backbone) for
federated **LoRA** finetuning of the foundation model on LIBERO. The recipe:

* Start from the BASE checkpoint ``nvidia/GR00T-N1.7-3B`` (federated finetuning
  of the foundation model), embodiment ``LIBERO_PANDA`` (value ``"libero_sim"``,
  projector slot index 2 — already present in the base model's
  ``max_num_embodiments``-sized embodiment-conditioned MLP, so no projector
  surgery is needed when loading from base; the embodiment is fed per-batch as
  ``embodiment_id``).
* Tune flags ``tune_llm=False, tune_visual=False, tune_projector=True,
  tune_diffusion_model=True, tune_vlln=True`` → the whole action head is
  trainable, nothing in the backbone.
* LoRA (wired here — Isaac-GR00T ships no PEFT) on the backbone language model
  (``model.backbone.model.language_model``) → adds trainable LoRA adapters.
* FL shared scope = ``{n: p for n, p in model.named_parameters()
  if p.requires_grad}`` = **LoRA adapters + action head**.

This adapter deliberately does NOT reuse ``Gr00tN1d7Pipeline._create_model``:
that path has a ``mask_token`` branch that AttributeErrors on N1.7 and raises on
any missing/unexpected key (so it rejects custom LoRA keys). We write our own
``AutoModel.from_pretrained`` load (mirroring ``setup.py:82-95``) after
``import gr00t.model`` (which registers ``Gr00tN1d7`` with ``AutoModel`` /
``AutoProcessor`` / ``AutoConfig``).

Config surface (``BackendConfig``):

    backend:
      name: groot
      pretrained_path: nvidia/GR00T-N1.7-3B   # or a local snapshot dir
      lora:
        r: 16
        alpha: 32
        attach_to: backbone.model.language_model   # default; or "action_head"
        target_modules: [q_proj, k_proj, v_proj, o_proj,
                         gate_proj, up_proj, down_proj]   # Qwen3-VL names.
                         # For attach_to: action_head use the diffusers names
                         # [to_q, to_k, to_v, to_out.0, ff.net.0.proj, ff.net.2].
      extra:
        embodiment_tag: LIBERO_PANDA          # default
        state_dropout_prob: 0.2
        dtype: bfloat16                        # bf16 autocast (weights stay fp32)
        gradient_checkpointing: true
    data:
      # a single LIBERO suite dir
      repo_id: /path/to/libero_spatial_no_noops_1.0.0_lerobot
      batch_size: 16
      num_workers: 4
      extra:
        video_backend: torchcodec             # or "pyav" / "decord"

This module is written against the Isaac-GR00T API (``third_party/Isaac-GR00T``)
and imports cleanly without gr00t installed (all heavy imports are
function-local). Points flagged ``VERIFY ON GPU`` mark the load-bearing
assumptions about that API.

"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from decent_vla.dataset import EpisodeMeta
from decent_vla.support.optim import build_optimizer as make_optimizer
from decent_vla.support.parameters import (
    apply_trainable_patterns,
    load_model_checkpoint,
    set_model_state,
    trainable_state,
)
from decent_vla.support.training import cycle_loader, dataloader_kwargs

if TYPE_CHECKING:
    from decent_vla.config import BackendConfig, DataConfig, OptimConfig

# Isaac-GR00T is optional (Python 3.10 only) and the tests stub it, so it is
# imported where it is used, as are the modules the tests patch.
# The GR00T adapter is kept in one module, past pylint's line limit.
# pylint: disable=import-outside-toplevel,too-many-lines

log = logging.getLogger(__name__)

# Default LoRA targets for the Qwen3-VL language model — the attention + MLP
# Linear names verified against transformers 4.57.3's Qwen3-VL.
#
# These are WRONG for `attach_to: action_head`. That subtree is diffusers-shaped
# (gr00t/model/modules/dit.py builds diffusers' Attention + FeedForward), so its
# Linear leaves are `to_q`/`to_k`/`to_v`/`to_out.0`, `ff.net.0.proj`, `ff.net.2`,
# `norm1.linear`, `proj_out_1`, `proj_out_2` — enumerated on the real N1.7
# checkpoint, not guessed. An arm targeting the action head must spell them out.
# `_assert_targets_match` turns a wrong name into an error at build time rather
# than a silently smaller adapter set.
_DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Default LoRA attachment when `backend.lora.attach_to` is not given:
# arm, adapters on the VLM with the action head fully trainable.
_DEFAULT_LORA_ATTACH_TO = "backbone.model.language_model"

# Default base checkpoint and embodiment for the federated LIBERO recipe.
_DEFAULT_BASE_CKPT = "nvidia/GR00T-N1.7-3B"
_DEFAULT_EMBODIMENT = "LIBERO_PANDA"  # -> value "libero_sim", projector idx 2


def _resolve_module_path(model, path: str):
    """Walk a dotted attribute path; return (parent, final_attr, module).

    Returning the parent as well as the module is what lets the caller rebind
    the PEFT wrapper at an arbitrary depth.
    """
    parts = path.split(".")
    obj = model
    for i, part in enumerate(parts[:-1]):
        nxt = getattr(obj, part, None)
        if nxt is None:
            children = (
                [n for n, _ in obj.named_children()]
                if hasattr(obj, "named_children")
                else "?"
            )
            raise AttributeError(
                f"Could not resolve LoRA attach_to={path!r}: "
                f"{'.'.join(parts[:i + 1])!r} does not exist. "
                f"Available at that level: {children}"
            )
        obj = nxt
    leaf = getattr(obj, parts[-1], None)
    if leaf is None:
        children = (
            [n for n, _ in obj.named_children()]
            if hasattr(obj, "named_children")
            else "?"
        )
        raise AttributeError(
            f"Could not resolve LoRA attach_to={path!r}: {parts[-1]!r} does not "
            f"exist on {'.'.join(parts[:-1]) or 'the model root'}. "
            f"Available: {children}"
        )
    return obj, parts[-1], leaf


def _assert_targets_match(module, targets, path: str) -> None:
    """Every requested target name must hit at least one Linear.

    PEFT raises only when *all* targets miss; one bad name among several is
    silently dropped, which quietly shrinks the adapted set — and with it the
    trainable/uplink parameter counts an arm is measured by. Cheap to check
    here, expensive to notice 50 rounds later.
    """

    def matches(key: str, t: str) -> bool:  # peft's check_target_module_exists
        return key == t or key.endswith("." + t)

    if isinstance(targets, str):  # regex form: PEFT's business, not ours
        return
    names = [n for n, m in module.named_modules() if isinstance(m, torch.nn.Linear)]
    missed = [t for t in targets if not any(matches(n, t) for n in names)]
    if missed:
        leaves = sorted({n.rsplit(".", 1)[-1] for n in names})
        raise ValueError(
            f"LoRA target_modules {missed} match no Linear under {path!r}. "
            f"Linear leaf names available there: {leaves}"
        )


class GrootBackend:
    """Train an Isaac-GR00T N1.7 policy through the Flower ClientApp."""

    def __init__(self, cfg: BackendConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        # Typed `Any`: the GR00T objects are set by `from_config`.
        self._model: Any = None  # Gr00tN1d7
        self._processor: Any = (
            None  # Gr00tN1d7Processor (statistics set once, from every suite)
        )
        self._embodiment_value: str = "libero_sim"
        self._modality_configs: dict[str, Any] | None = None  # MODALITY_CONFIGS[emb]
        self._autocast_dtype: torch.dtype | None = None
        self._stats_initialized = False  # processor.set_statistics done?

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: BackendConfig, device: torch.device) -> GrootBackend:
        """Load the base GR00T model, wire LoRA, build the processor.

        Mirrors ``gr00t/model/gr00t_n1d7/setup.py:82-95`` for the model load
        but bypasses the buggy ``_create_model`` (see module docstring).
        """
        # Heavy imports kept local to the constructor so the module imports
        # without Isaac-GR00T installed.
        # Imported for its side effect: it registers Gr00tN1d7 with
        # AutoModel/AutoProcessor.
        import gr00t.model  # noqa: F401  # pylint: disable=unused-import
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.embodiment_tags import EmbodimentTag
        from transformers import AutoModel

        self = cls(cfg, device)
        extra = cfg.extra or {}

        # ---- resolve embodiment ----
        emb_tag = EmbodimentTag.resolve(
            extra.get("embodiment_tag", _DEFAULT_EMBODIMENT)
        )
        self._embodiment_value = emb_tag.value  # "libero_sim"
        if self._embodiment_value not in MODALITY_CONFIGS:
            raise ValueError(
                "No registered modality config for embodiment "
                f"{self._embodiment_value!r}. Known: {sorted(MODALITY_CONFIGS)}. "
                "(LIBERO is pre-registered as 'libero_sim' in "
                "gr00t/configs/data/embodiment_configs.py.)"
            )
        self._modality_configs = MODALITY_CONFIGS[self._embodiment_value]

        # ---- model load (our own, not Pipeline._create_model) ----
        base_ckpt = cfg.pretrained_path or _DEFAULT_BASE_CKPT
        transformers_loading_kwargs = {
            "trust_remote_code": True,
            "local_files_only": bool(extra.get("local_files_only", False)),
        }
        log.info(
            "Loading GR00T base model from %s (embodiment=%s)",
            base_ckpt,
            self._embodiment_value,
        )
        model = AutoModel.from_pretrained(
            base_ckpt,
            tune_llm=bool(extra.get("tune_llm", False)),
            tune_visual=bool(extra.get("tune_visual", False)),
            tune_projector=bool(extra.get("tune_projector", True)),
            tune_diffusion_model=bool(extra.get("tune_diffusion_model", True)),
            tune_vlln=bool(extra.get("tune_vlln", True)),
            state_dropout_prob=float(extra.get("state_dropout_prob", 0.2)),
            backbone_trainable_params_fp32=True,
            load_bf16=bool(extra.get("load_bf16", False)),
            transformers_loading_kwargs=transformers_loading_kwargs,
            **transformers_loading_kwargs,
        )
        model.to(device)
        self._model = model

        # ---- optional gradient checkpointing (supported per the API map) ----
        if bool(extra.get("gradient_checkpointing", False)):
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            else:  # pragma: no cover - depends on transformers version
                log.warning(
                    "gradient_checkpointing requested but model has no enable() method"
                )

        # ---- LoRA on the backbone language model (we wire PEFT ourselves) ----
        if cfg.lora is not None:
            self._apply_lora(model, cfg.lora)

        # ---- Axis 1 (backend.trainable_params): generic pattern freeze ----
        # Final override on requires_grad, composing with (after) the native
        # tune_* flags and LoRA above.
        if cfg.trainable_params is not None:
            apply_trainable_patterns(model, cfg.trainable_params)

        # ---- processor (state/action normalization, tokenization, embodiment) ----
        self._processor = self._build_processor(
            base_ckpt, extra, transformers_loading_kwargs
        )

        # ---- compute dtype (bf16 autocast; weights stay fp32, as in lerobot) ----
        dtype = extra.get("dtype")
        if dtype == "bfloat16":
            self._autocast_dtype = torch.bfloat16
        elif dtype in (None, "float32", "fp32"):
            self._autocast_dtype = None
        else:
            raise ValueError(f"Unsupported backend.extra.dtype: {dtype!r}")

        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        log.info(
            "GR00T trainable params (LoRA + action head): %d / %d (%.2f%%)",
            n_train,
            n_total,
            100.0 * n_train / max(n_total, 1),
        )
        return self

    def _apply_lora(self, model, lora_cfg) -> None:
        """Attach LoRA adapters to the submodule named by ``lora.attach_to``.

        Isaac-GR00T has no PEFT integration, so we call ``get_peft_model``
        ourselves and rebind the wrapper in place, leaving every other part of
        the network referencing the same module objects.

        Two attachment points are in use:

        * ``backbone.model.language_model`` (the default) — the Qwen3-VL decoder
          (``gr00t/model/modules/qwen3_backbone.py:80-88``). Adapts the VLM,
          action head stays fully trainable from the ``tune_*`` flags.
        * ``action_head`` — the inverse arm: backbone frozen, the 1.62B action
          head adapted instead. Its Linear leaves are diffusers-shaped
          (``to_q``/``to_k``/``to_v``/``to_out.0``, ``ff.net.0.proj``,
          ``ff.net.2``), NOT the Qwen names — see ``_DEFAULT_LORA_TARGETS``.

        We do NOT use ``support/lora.py::apply_peft``: that helper picks a
        submodule by attr-name priority and re-assigns on the model root, which
        cannot express a path three levels deep.
        """
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "GR00T LoRA requested but `peft` is not installed. "
                "Install with: pip install -e '.[peft]'"
            ) from exc

        path = getattr(lora_cfg, "attach_to", None) or _DEFAULT_LORA_ATTACH_TO
        parent, attr, target = _resolve_module_path(model, path)

        targets = lora_cfg.target_modules
        if not targets:
            targets = list(_DEFAULT_LORA_TARGETS)
        _assert_targets_match(target, targets, path)

        log.info(
            "Applying LoRA to %s: r=%d alpha=%d targets=%s",
            path,
            lora_cfg.r,
            lora_cfg.alpha,
            targets,
        )
        peft_cfg = LoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.alpha,
            lora_dropout=lora_cfg.dropout,
            # A string is a regular expression over module names; keep it whole.
            target_modules=targets if isinstance(targets, str) else list(targets),
            bias=lora_cfg.bias,
            task_type=lora_cfg.task_type,  # left None for a VLA backbone
        )
        # get_peft_model mutates `target` and returns a PeftModel wrapper;
        # rebind it on its parent so the path now carries the adapters.
        setattr(parent, attr, get_peft_model(target, peft_cfg))

    def _build_processor(
        self, base_ckpt: str, extra: dict, transformers_loading_kwargs: dict
    ):
        """Build the GR00T processor with the LIBERO modality config injected.

        Mirrors ``setup.py:155`` (``AutoProcessor.from_pretrained(<ckpt>,
        modality_configs=..., state_dropout_prob=..., ...)``). The processor
        owns state/action normalization, VLM tokenization, image transforms and
        the ``embodiment_id`` injection. Its ``.collator`` (a
        ``Gr00tN1d7DataCollator``) is what we use as the DataLoader collate_fn.

        IMPORTANT: the base checkpoint's ``statistics.json`` does NOT contain
        ``libero_sim`` stats (LIBERO is a posttrain embodiment). The processor
        therefore cannot normalize LIBERO state/action until
        ``set_statistics`` is called with stats computed from the actual
        dataset. ``build_dataloader`` and ``build_policy`` do that on first call
        (via the upstream ``ShardedMixtureDataset.merge_statistics`` path) — see
        ``_wire_statistics``.
        """
        from transformers import AutoProcessor

        modality_configs = {self._embodiment_value: self._modality_configs}
        processor = AutoProcessor.from_pretrained(
            base_ckpt,
            modality_configs=modality_configs,
            state_dropout_prob=float(extra.get("state_dropout_prob", 0.2)),
            transformers_loading_kwargs=transformers_loading_kwargs,
            **transformers_loading_kwargs,
        )
        return processor

    # ------------------------------------------------------------------
    # training loop primitives
    # ------------------------------------------------------------------

    def build_dataloader(
        self, data_cfg: DataConfig, partition_indices: list[int] | None
    ) -> Iterator[Any]:
        """Build a cycling iterator over collated GR00T training batches.

        ``partition_indices`` are **episode indices** (GR00T data is episodic).
        ``None`` -> use every episode.

        GR00T's ``ShardedSingleStepDataset`` is shard-based (not map-style), and
        its constituent timesteps are only processed once a ``processor`` with
        dataset statistics is attached. We:

          1. Wire normalization statistics into the processor from every
             episode of every suite (``_wire_statistics``), independently of
             the partition, so all clients and evaluation share one scale.
          2. Build a per-client ``ShardedSingleStepDataset`` restricted to the
             partition's episodes (``build_partitioned_dataset``) and attach
             the processor to it (so ``get_shard`` works).
          3. Flatten the sharded dataset into a torch **map-style** dataset
             (``_FlattenedShardDataset``) of individual processed timesteps and
             drive it with a plain ``torch.utils.data.DataLoader`` whose
             ``collate_fn`` is ``processor.collator``. The collator yields a
             ``BatchFeature({"inputs": {...}})``.

        VERIFY ON GPU:
          * ``processor.collator`` is the right collate_fn and the resulting
            ``BatchFeature`` carries everything ``model.forward`` needs.
          * memory: ``_FlattenedShardDataset`` materializes shard *index*
            metadata eagerly but loads each shard's timesteps lazily per
            ``__getitem__``; for big partitions consider ``num_workers``.
        """
        from torch.utils.data import ConcatDataset, DataLoader

        extra = data_cfg.extra or {}
        video_backend = extra.get("video_backend", "torchcodec")

        # Cross-suite support: GR00T's LIBERO is 4 separate suite datasets
        # (spatial/object/goal/10). `list_episodes` assigns GLOBAL episode indices
        # across the suites in path order; here we map the client's global episode
        # partition back to per-suite LOCAL episode indices using the same offsets.
        paths = self._resolve_dataset_paths(data_cfg)
        offsets = _suite_offsets(paths)  # [(path, global_start, n_episodes), ...]
        per_suite: list[tuple[str, list[int] | None]] = []
        for path, start, n in offsets:
            if partition_indices is None:
                per_suite.append((path, None))
            else:
                local = sorted(
                    gi - start for gi in partition_indices if start <= gi < start + n
                )
                if local:
                    per_suite.append((path, local))
        if not per_suite:
            raise ValueError(
                f"GR00T partition {partition_indices!r} matched no episodes "
                f"across {paths}"
            )

        # Statistics from every suite, not only the ones in this client's
        # partition: the shared model must see the same state/action scale on
        # every client and at eval.
        self._wire_statistics(
            paths,
            video_backend=video_backend,
            video_backend_kwargs=extra.get("video_backend_kwargs"),
            shard_size=int(extra.get("shard_size", 2**10)),
        )
        # Build one filtered ShardedSingleStepDataset per suite, then flatten + concat.
        sharded_list = self._build_datasets(
            per_suite,
            video_backend=video_backend,
            video_backend_kwargs=extra.get("video_backend_kwargs"),
            shard_size=int(extra.get("shard_size", 2**10)),
            episode_sampling_rate=float(extra.get("episode_sampling_rate", 1.0)),
            seed=data_cfg.seed,
            allow_padding=bool(extra.get("allow_padding", False)),
        )
        for s in sharded_list:
            s.set_processor(self._processor)
        lazy_dp = bool(extra.get("lazy_episode_datapoints", False))
        flats = [
            _FlattenedShardDataset(
                s,
                lazy_datapoints=lazy_dp,
                episode_cache_size=int(extra.get("episode_cache_size", 0)),
            )
            for s in sharded_list
        ]
        if lazy_dp:
            log.info(
                "GR00T client dataloader: lazy-datapoint mode ON "
                "(global shuffle preserved; raw episodes cached per worker, "
                "cache_size=%s)",
                extra.get("episode_cache_size", 0) or "unbounded",
            )
        combined = flats[0] if len(flats) == 1 else ConcatDataset(flats)
        if len(combined) == 0:
            raise ValueError(
                f"GR00T partition {partition_indices!r} produced 0 timesteps "
                f"across {[p for p, _ in per_suite]} — empty/invalid partition."
            )
        log.info(
            "GR00T client dataloader: %d suite(s), %s episodes -> %d shards "
            "-> %d timesteps",
            len(flats),
            "all" if partition_indices is None else len(partition_indices),
            sum(len(s) for s in sharded_list),
            len(combined),
        )

        kwargs = dataloader_kwargs(
            data_cfg, self.device, collate_fn=self._processor.collator
        )
        if bool(extra.get("shard_grouped_batches", False)):
            # See _ShardGroupedBatchSampler: a global shuffle over ~30 shards
            # re-decodes a whole ~1000-timestep shard for every single sample.
            groups = _shard_groups(combined)
            sampler = _ShardGroupedBatchSampler(
                groups,
                batch_size=data_cfg.batch_size,
                # The client seeds the process with the run seed plus the round,
                # so a client rebuilt in a later round draws other batches.
                seed=torch.initial_seed(),
                drop_last=bool(extra.get("drop_last", False)),
            )
            if len(sampler) == 0:
                # cycle_loader would restart the empty loader forever.
                raise ValueError(
                    "GR00T shard-grouped sampler yields no batches: every one of "
                    f"the {len(groups)} shard groups ({len(combined)} timesteps) "
                    f"is smaller than batch_size={data_cfg.batch_size} with "
                    "drop_last; lower data.batch_size or set "
                    "data.extra.drop_last: false."
                )
            kwargs["batch_sampler"] = sampler
            log.info(
                "GR00T client dataloader: shard-grouped batches ON "
                "(%d shard groups, %d batches/epoch, ~%.0f samples per shard load)",
                len(groups),
                len(sampler),
                (len(combined) / len(groups)) if groups else 0.0,
            )
        else:
            kwargs["batch_size"] = data_cfg.batch_size
            kwargs["shuffle"] = True
            kwargs["drop_last"] = False
        return cycle_loader(DataLoader(combined, **kwargs))

    def _wire_statistics(
        self,
        paths: list[str],
        *,
        video_backend: str,
        video_backend_kwargs: dict | None,
        shard_size: int,
    ) -> None:
        """Set the processor's normalization statistics from every suite, once.

        Passing every suite's full dataset to a single ``ShardedMixtureDataset``
        runs upstream's ``merge_statistics`` across them and sets the result on
        the processor. The statistics depend only on ``paths``, never on a
        client's episode partition, so every client trains, and evaluation runs,
        on the same scale. We discard the mixture and its datasets.
        ``override_pretraining_statistics`` because the base processor has no
        ``libero_sim`` stats to begin with.
        """
        if self._stats_initialized:
            return
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset

        datasets = self._build_datasets(
            [(p, None) for p in paths],
            video_backend=video_backend,
            video_backend_kwargs=video_backend_kwargs,
            shard_size=shard_size,
            episode_sampling_rate=1.0,
            seed=0,
            allow_padding=False,
        )
        ShardedMixtureDataset(
            datasets=datasets,
            weights=[1.0] * len(datasets),
            processor=self._processor,
            seed=0,
            training=True,
            override_pretraining_statistics=True,
        )
        self._stats_initialized = True

    def _build_datasets(
        self,
        per_suite: list[tuple[str, list[int] | None]],
        *,
        video_backend: str,
        video_backend_kwargs: dict | None,
        shard_size: int,
        episode_sampling_rate: float,
        seed: int,
        allow_padding: bool,
    ) -> list:
        """Build one ShardedSingleStepDataset per suite, filtered to its episodes."""
        from decent_vla.adapters.groot._dataset import build_partitioned_dataset

        return [
            build_partitioned_dataset(
                dataset_path=path,
                embodiment_tag_value=self._embodiment_value,
                # Set by `from_config` before any dataset is built.
                modality_configs=cast(dict[str, Any], self._modality_configs),
                keep_episode_indices=local_eps,
                video_backend=video_backend,
                video_backend_kwargs=video_backend_kwargs,
                shard_size=shard_size,
                episode_sampling_rate=episode_sampling_rate,
                seed=seed,
                allow_padding=allow_padding,
            )
            for path, local_eps in per_suite
        ]

    def compute_loss(self, batch: Any) -> dict[str, torch.Tensor]:
        """Forward pass. ``Gr00tN1d7.forward(inputs_dict)`` returns a dict-like
        ``BatchFeature`` with ``"loss"`` (flow-matching MSE).

        The collator wraps the batch as ``BatchFeature({"inputs": {...}})``, so
        the model expects the inner dict positionally: ``model(batch["inputs"])``
        (equivalent to ``model(**collated)`` -> ``forward(inputs=...)``).
        """
        self._model.train()
        # The collator returns a transformers BatchFeature, which is a UserDict
        # (NOT a dict subclass) — an isinstance(batch, dict) check fails and would
        # pass the doubly-wrapped {"inputs": {...}} straight to the model, so the
        # backbone can't find input_ids at the top level. Check membership directly.
        try:
            inner = batch["inputs"] if "inputs" in batch else batch
        except (TypeError, KeyError):
            inner = batch
        if self._autocast_dtype is not None:
            with torch.autocast(
                device_type=self.device.type, dtype=self._autocast_dtype
            ):
                out = self._model(inner)
        else:
            out = self._model(inner)

        loss = out["loss"]
        result: dict[str, torch.Tensor] = {"loss": loss}
        # Surface scalar extras (e.g. "action_loss") as detached metrics, like
        # the lerobot adapter does for lerobot's output_dict.
        try:
            items = out.items()
        except AttributeError:  # pragma: no cover - non-mapping output
            items = []
        for k, v in items:
            if k == "loss":
                continue
            if isinstance(v, torch.Tensor) and v.numel() == 1:
                result[k] = v.detach()
        return result

    def build_optimizer(
        self, optim_cfg: OptimConfig
    ) -> tuple[torch.optim.Optimizer, object | None]:
        """Build the optimizer and LR scheduler over the trainable parameters."""
        return make_optimizer(self._model, optim_cfg)

    def get_state(self, scope: str = "shared") -> dict[str, torch.Tensor]:
        """Clone the trainable tensors of `scope`: "shared", "personal" or "all"."""
        return trainable_state(self._model, self.cfg.shared_params, scope)

    def set_state(  # pylint: disable=unused-argument  # `scope`: backend interface
        self, state: dict[str, torch.Tensor], scope: str = "shared"
    ) -> None:
        """Load `state` into the model; `scope` is implied by the keys given."""
        set_model_state(self._model, state)

    def load_checkpoint(self, path: str) -> None:
        """Load the model weights of a server checkpoint."""
        load_model_checkpoint(self._model, path, self.device, "GR00T model")

    # ------------------------------------------------------------------
    # inference (eval path — out of scope this pass)
    # ------------------------------------------------------------------

    def build_policy(self):
        """Return a GrootPolicy over the (FL-aggregated) in-memory model+processor.

        The processor carries NO LIBERO normalization statistics until they are
        wired from the dataset. ``build_dataloader`` does that during training,
        but at eval it never runs, so without wiring them here the model's
        actions can't be un-normalized and eval is garbage. We wire them
        (idempotent) from ``backend.extra.eval_dataset_paths`` (falls back to
        ``dataset_paths``) and load the per-key state/action index ranges from
        the dataset's ``meta/modality.json``.
        """
        from decent_vla.adapters.groot.policy import GrootPolicy

        extra = self.cfg.extra or {}
        paths = extra.get("eval_dataset_paths") or extra.get("dataset_paths")
        if not paths:
            raise ValueError(
                "GR00T build_policy needs dataset paths to wire normalization "
                "statistics + modality ranges at eval time. Set "
                "backend.extra.eval_dataset_paths (or dataset_paths) in the eval "
                "config."
            )
        if isinstance(paths, str):
            paths = [paths]

        # 1) wire LIBERO normalization stats into the processor (idempotent),
        #    through the same all-suite path that training uses.
        if not self._stats_initialized:
            log.info(
                "eval: wiring GR00T normalization statistics from %d suite(s)",
                len(paths),
            )
            self._wire_statistics(
                paths,
                video_backend=extra.get(
                    "eval_video_backend", extra.get("video_backend", "pyav")
                ),
                video_backend_kwargs=extra.get("video_backend_kwargs"),
                shard_size=int(extra.get("shard_size", 2**10)),
            )

        # 2) per-key index ranges from the dataset modality.json
        state_ranges, action_ranges = _load_modality_ranges(paths[0])

        video_key_map = extra.get("eval_video_key_map") or {
            "image": "image",
            "wrist_image": "image2",
        }
        return GrootPolicy(
            self._model,
            self._processor,
            embodiment_value=self._embodiment_value,
            modality_configs=self._modality_configs,
            device=self.device,
            state_index_ranges=state_ranges,
            action_index_ranges=action_ranges,
            video_key_map=video_key_map,
            autocast_dtype=self._autocast_dtype,
            replan_steps=extra.get("eval_replan_steps"),
            gripper_transform=extra.get("eval_gripper_transform", "normalize_invert"),
        )

    # ------------------------------------------------------------------
    # metadata
    # ------------------------------------------------------------------

    @property
    def model(self) -> torch.nn.Module:
        """The GR00T model module."""
        return self._model

    @property
    def name(self) -> str:
        """The backend name, with the embodiment."""
        return f"groot:n1d7:{self._embodiment_value}"

    # ------------------------------------------------------------------
    # Episode metadata used by deterministic site partitioning
    # ------------------------------------------------------------------

    @staticmethod
    def list_episodes(data_cfg: DataConfig) -> list[EpisodeMeta]:
        """Episode -> task metadata for the generic partitioner, across 1+ suites.

        GR00T's LIBERO is 4 separate suite datasets. We assign GLOBAL episode
        indices cumulatively in dataset-path order (suite k: ``offset_k +
        local_episode_index``), matching the offsets ``build_dataloader`` uses to
        map a client's global episode partition back to per-suite LOCAL indices.
        Task indices are unified across suites by task NAME, so
        ``task_round_robin`` partitions over ALL tasks (e.g. all 40 LIBERO tasks
        across the 4 suites). Reads only ``meta/episodes.jsonl`` per suite (cheap,
        callable before any backend instance exists).

        Dataset paths: ``data.repo_id`` (str or list) /
        ``data.extra['dataset_paths']`` / ``['dataset_path']`` / ``['root']``.
        """
        paths = GrootBackend._resolve_dataset_paths(data_cfg)
        out: list[EpisodeMeta] = []
        global_task_index: dict[str, int] = {}
        offset = 0
        for path in paths:
            episodes_path = Path(path) / "meta" / "episodes.jsonl"
            if not episodes_path.is_file():
                raise FileNotFoundError(
                    f"GR00T list_episodes: {episodes_path} not found. data paths "
                    "must point at LeRobot v2.x dirs with meta/episodes.jsonl."
                )
            n = 0
            with episodes_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ep = json.loads(line)
                    local_idx = int(ep["episode_index"])
                    # An episode's task is the first entry of its "tasks" list
                    # (LeRobot convention). Unify task ids across suites by name.
                    tasks = ep.get("tasks")
                    if isinstance(tasks, list) and tasks:
                        task_name = str(tasks[0])
                    elif tasks is None:
                        task_name = "unknown"
                    else:
                        task_name = str(tasks)
                    tidx = global_task_index.setdefault(
                        task_name, len(global_task_index)
                    )
                    out.append(
                        EpisodeMeta(
                            episode_index=offset + local_idx,
                            task_index=tidx,
                            task_name=task_name,
                        )
                    )
                    n = max(n, local_idx + 1)
            offset += n
        out.sort(key=lambda m: m.episode_index)
        return out

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_dataset_paths(data_cfg: DataConfig) -> list[str]:
        """Resolve one or more LeRobot v2.x suite dirs from the data config.

        Accepts a list (cross-suite: all 4 LIBERO suites) or a single path.
        Order: ``data.extra['dataset_paths']`` (list) -> ``data.repo_id`` (str or
        list) -> ``data.extra['dataset_path']`` -> ``data.extra['root']``. Values
        are local paths (GR00T reads files from disk, not the HF hub).
        """
        extra = data_cfg.extra or {}
        paths = extra.get("dataset_paths")
        if isinstance(paths, str):  # a single path, not a list of them
            paths = [paths]
        if not paths:
            single = data_cfg.repo_id or extra.get("dataset_path") or extra.get("root")
            if isinstance(single, list | tuple):
                paths = list(single)
            elif single:
                paths = [single]
        if not paths:
            raise ValueError(
                "GR00T backend requires dataset path(s) via data.repo_id "
                "(str or list), data.extra['dataset_paths'] (list), or "
                "data.extra['dataset_path']/['root'] pointing at LeRobot v2.x "
                "LIBERO suite dir(s)."
            )
        return [str(p) for p in paths]


def _load_modality_ranges(dataset_path):
    """Load per-key state/action index ranges from a dataset's meta/modality.json.

    Returns ({state_key: (start, end)}, {action_key: (start, end)}) — the slices
    of the flat observation.state / action vectors each modality key occupies
    (LIBERO: state x:(0,1)..yaw:(5,6),gripper:(6,8); action gripper:(6,7)).
    """
    mj = Path(dataset_path) / "meta" / "modality.json"
    with mj.open(encoding="utf-8") as f:
        m = json.load(f)
    state = {k: (int(v["start"]), int(v["end"])) for k, v in m["state"].items()}
    action = {k: (int(v["start"]), int(v["end"])) for k, v in m["action"].items()}
    return state, action


def _count_episodes(dataset_path: str) -> int:
    """Count the episodes of a LeRobot v2.x suite (lines of meta/episodes.jsonl)."""
    p = Path(dataset_path) / "meta" / "episodes.jsonl"
    with p.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _suite_offsets(paths: list[str]) -> list[tuple[str, int, int]]:
    """Per-suite ``(path, global_start, n_episodes)`` in path order.

    The cumulative ``global_start`` is the SAME offset ``list_episodes`` uses to
    assign global episode indices, so ``global_index - global_start`` recovers the
    per-suite LOCAL episode index (which ``_FilteredEpisodeLoader`` filters on).
    LeRobot episode indices are contiguous 0..n-1, so the line count == n.
    """
    out: list[tuple[str, int, int]] = []
    start = 0
    for p in paths:
        n = _count_episodes(p)
        out.append((p, start, n))
        start += n
    return out


class _FlattenedShardDataset:
    """Map-style view over a shard-based ``ShardedSingleStepDataset``.

    GR00T's sharded dataset exposes ``__len__`` = number of *shards* and
    ``get_shard(i)`` = a list of fully-processed timesteps (each already passed
    through ``processor`` via ``get_datapoint``). To drive a deterministic
    ``torch.utils.data.DataLoader`` we present a flat index over *timesteps*:
    item ``i`` maps to ``(shard_idx, offset_in_shard)`` and ``__getitem__``
    loads that shard and returns the one timestep.

    A simple per-instance one-shard cache avoids re-decoding the same shard for
    consecutive indices (the DataLoader's sampler shuffles globally, so the
    cache hit rate depends on shuffle order; with ``num_workers>0`` each worker
    holds its own cache). This trades a little CPU for avoiding loading all
    shards into RAM at once.

    VERIFY ON GPU: ``get_shard`` decodes video for every timestep in the shard,
    so a cache miss is expensive. If throughput is poor, the cleaner option is
    to iterate the upstream ``ShardedMixtureDataset`` (IterableDataset) directly
    and wrap *that* in a DataLoader with ``batch_size`` set; this map-style
    flattener was chosen for deterministic, restartable per-round FL batches.
    """

    def __init__(
        self, sharded, lazy_datapoints: bool = False, episode_cache_size: int = 0
    ):
        self._sharded = sharded
        # Eagerly build the (shard_idx, offset) index from per-shard lengths —
        # cheap (no data load), uses ShardedDataset.get_shard_length.
        self._index: list[tuple[int, int]] = []
        for shard_idx in range(len(sharded)):
            shard_len = int(sharded.get_shard_length(shard_idx))
            for offset in range(shard_len):
                self._index.append((shard_idx, offset))
        self._cache_shard_idx: int | None = None
        self._cache_shard: list | None = None

        # --- lazy-datapoint mode -------------------------------------------
        # get_shard() builds a shard's datapoints by walking its episodes in
        # order and, within each, its assigned step indices. Flattening that
        # same walk gives (episode, step) for every global index, matching
        # self._index position-for-position — so the dataset's ordering, and
        # therefore what `shuffle=True` draws, is byte-for-byte unchanged.
        self._lazy_datapoints = bool(lazy_datapoints)
        self._episode_cache_size = int(episode_cache_size)
        self._flat: list[tuple[int, int]] | None = None
        self._ep_cache: OrderedDict = OrderedDict()
        if self._lazy_datapoints:
            flat: list[tuple[int, int]] = []
            for shard_idx in range(len(sharded)):
                for ep_idx, step_indices in sharded.sharded_episodes[shard_idx]:
                    for step in step_indices:
                        flat.append((int(ep_idx), int(step)))
            if len(flat) != len(self._index):
                raise RuntimeError(
                    "lazy flat index disagrees with the shard index "
                    f"({len(flat)} vs {len(self._index)}) — refusing to train on a "
                    "dataset whose ordering would differ from the sharded path."
                )
            self._flat = flat

    def __getstate__(self):
        # Workers are spawned, so the dataset is pickled to each one. Never ship
        # a warm episode cache through that pipe (43 MB/episode).
        state = dict(self.__dict__)
        state["_ep_cache"] = OrderedDict()
        state["_cache_shard"] = None
        state["_cache_shard_idx"] = None
        return state

    def _episode(self, ep_idx: int):
        """Raw episode DataFrame for ``ep_idx``, cached per worker."""
        ep = self._ep_cache.get(ep_idx)
        if ep is not None:
            self._ep_cache.move_to_end(ep_idx)
            return ep
        ep = self._sharded.episode_loader[ep_idx]
        self._ep_cache[ep_idx] = ep
        if self._episode_cache_size and len(self._ep_cache) > self._episode_cache_size:
            self._ep_cache.popitem(last=False)
        return ep

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int):
        if self._lazy_datapoints:
            assert self._flat is not None
            ep_idx, step = self._flat[i]
            return self._sharded.get_datapoint(self._episode(ep_idx), step)
        shard_idx, offset = self._index[i]
        if shard_idx != self._cache_shard_idx:
            # Load (and process) the whole shard, then cache it.
            self._cache_shard = self._sharded.get_shard(shard_idx)
            self._cache_shard_idx = shard_idx
        assert self._cache_shard is not None
        return self._cache_shard[offset]


def _shard_groups(combined) -> list[list[int]]:
    """Group ``combined``'s global indices by the shard each one comes from.

    ``combined`` is either a single ``_FlattenedShardDataset`` or a
    ``ConcatDataset`` of one per LIBERO suite; ``sub._index[i]`` is that
    sub-dataset's ``(shard_idx, offset)`` for local index ``i``.
    """
    from torch.utils.data import ConcatDataset

    subs = combined.datasets if isinstance(combined, ConcatDataset) else [combined]
    groups: list[list[int]] = []
    base = 0
    for sub in subs:
        by_shard: dict[int, list[int]] = {}
        # Same-module helper: reads the flattener's (shard, offset) index.
        # pylint: disable-next=protected-access
        for i, (shard_idx, _offset) in enumerate(sub._index):
            by_shard.setdefault(int(shard_idx), []).append(base + i)
        groups.extend(by_shard[k] for k in sorted(by_shard))
        base += len(sub)
    return groups


class _ShardGroupedBatchSampler:
    """Batch sampler that keeps every batch inside a single shard.

    ``_FlattenedShardDataset.__getitem__`` loads *and processes* an entire
    shard to return one timestep, keeping only that one shard cached. A LIBERO
    client partition is ~29 000 timesteps in ~30 shards of ~980, so under
    ``shuffle=True`` roughly 29 draws in 30 are cache misses and the full shard
    is decoded + processed once **per sample**: measured ~7.5 s/sample on the
    GR00T arms, with the GPU pinned at 0% util while the decode workers stayed
    CPU-bound. Worker count only ever bought a linear slice of that waste.

    Grouping each batch inside one shard, and emitting a shard's batches
    consecutively, makes one shard load serve ``shard_len / batch_size``
    batches (~30) instead of one sample. Shard order and within-shard order are
    redrawn every epoch from ``seed``, so batches stay deterministic and the
    run stays restartable.

    Trade-off: a batch's samples come from one shard rather than from the whole
    partition, so batches are no longer globally IID. A LIBERO shard is ~9-10
    whole episodes, so a batch still mixes episodes. Opt in per run with
    ``data.extra.shard_grouped_batches: true``; the default keeps the old
    globally-shuffled behaviour so in-flight arms are unaffected.
    """

    def __init__(self, groups, batch_size: int, seed: int = 0, drop_last: bool = False):
        self._groups = [list(g) for g in groups if g]
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._drop_last = bool(drop_last)
        self._epoch = 0
        if self._batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        self._len = sum(
            (
                (len(g) // self._batch_size)
                if self._drop_last
                else -(-len(g) // self._batch_size)
            )
            for g in self._groups
        )

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        rng = np.random.default_rng(self._seed + self._epoch)
        self._epoch += 1
        for group_idx in rng.permutation(len(self._groups)):
            idx = np.asarray(self._groups[group_idx], dtype=np.int64)
            rng.shuffle(idx)
            for start in range(0, len(idx), self._batch_size):
                batch = idx[start : start + self._batch_size].tolist()
                if self._drop_last and len(batch) < self._batch_size:
                    continue
                yield batch
