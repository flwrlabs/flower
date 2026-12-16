"""Server-side CRAFT aggregation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Pylint cannot infer callability for PyTorch's compiled linalg functions.
# pylint: disable=not-callable

StateDict = dict[str, torch.Tensor]


class CRAFT:
    """CRAFT aggregation with layerwise conflict mitigation."""

    def __init__(self, model: torch.nn.Module, server_lr: float) -> None:
        """Initialize CRAFT state reused across communication rounds."""
        self.server_step_size = server_lr
        # Cache the flattening layout once for this model architecture.
        self.state_specs = [
            _StateTensorSpec(name, tuple(tensor.shape), tensor.numel())
            for name, tensor in model.state_dict().items()
        ]
        self.flat_update_size = sum(spec.numel for spec in self.state_specs)
        self.previous_aggregate_update: torch.Tensor | None = None
        self.layer_group_slices = self._build_layer_group_slices(model)

    def aggregate(
        self,
        current_state: StateDict,
        client_states: Sequence[StateDict],
        sample_counts: list[int],
    ) -> StateDict:
        """Compute the next global state from successful, ordered Flower replies."""
        device = next(iter(current_state.values())).device
        updates = torch.stack(
            [
                self._client_update_vector(state, current_state, device)
                for state in client_states
            ]
        )
        weights = self._normalize_client_weights(updates.new_tensor(sample_counts))
        direction = self._compute_layerwise_craft_update(updates, weights)
        return self._apply_server_update(current_state, direction)

    def _compute_layerwise_craft_update(
        self,
        client_update_matrix: torch.Tensor,
        selected_client_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the flattened CRAFT update by solving each layer group."""
        layer_updates = []
        for layer_slice in self.layer_group_slices:
            previous_layer_update = (
                self.previous_aggregate_update[layer_slice]
                if self.previous_aggregate_update is not None
                else None
            )
            layer_update = self._solve_layer_group_update(
                layer_client_updates=client_update_matrix[:, layer_slice],
                selected_client_weights=selected_client_weights,
                previous_layer_update=previous_layer_update,
            )
            layer_updates.append(layer_update)

        aggregate_update = torch.cat(layer_updates)
        self.previous_aggregate_update = aggregate_update.detach().clone()
        return aggregate_update

    def _solve_layer_group_update(
        self,
        layer_client_updates: torch.Tensor,
        selected_client_weights: torch.Tensor,
        previous_layer_update: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Solve the CRAFT projection problem for one layer group.

        Variable names map to the paper notation as follows:
            - layer_client_updates: holds g_i^{t,q}.
            - update_directions: holds row-normalized local updates U(g_i^{t,q}).
            - reference_direction: holds hat{g}_t^q.
            - projection_residual: holds rho_t - U_t^q hat{g}_t^q.
        """
        if layer_client_updates.ndim != 2:
            raise ValueError("Layer client updates must be a 2-dimensional tensor.")

        layer_width = layer_client_updates.shape[1]
        client_update_norms = torch.linalg.vector_norm(layer_client_updates, dim=1)
        usable_client_mask = client_update_norms > 0
        if not torch.any(usable_client_mask):
            return layer_client_updates.new_zeros(layer_width)

        usable_updates = layer_client_updates[usable_client_mask]
        if usable_updates.shape[0] == 1:
            return usable_updates[0]

        usable_update_norms = client_update_norms[usable_client_mask]
        usable_client_weights = self._normalize_client_weights(
            selected_client_weights[usable_client_mask]
        )

        update_directions = torch.nan_to_num(
            usable_updates / usable_update_norms.unsqueeze(1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        reference_direction = self._normalized_reference_direction(
            previous_layer_update=previous_layer_update,
            layer_width=layer_width,
            like=layer_client_updates,
        )

        projection_residual = (
            usable_client_weights - update_directions @ reference_direction
        )
        layer_update = (
            reference_direction
            + torch.linalg.pinv(update_directions) @ projection_residual
        )

        if torch.linalg.vector_norm(layer_update) <= 0:
            return layer_client_updates.new_zeros(layer_width)
        return layer_update

    def _normalized_reference_direction(
        self,
        previous_layer_update: torch.Tensor | None,
        layer_width: int,
        like: torch.Tensor,
    ) -> torch.Tensor:
        """Return the previous layer update as a unit vector, or zero in round 0."""
        if previous_layer_update is None:
            return like.new_zeros(layer_width)

        previous_layer_update = previous_layer_update.to(
            device=like.device, dtype=like.dtype
        )
        if previous_layer_update.numel() != layer_width:
            raise ValueError(
                "Previous layer update has incompatible width: "
                f"{previous_layer_update.numel()} != {layer_width}"
            )

        previous_update_norm = torch.linalg.vector_norm(previous_layer_update)
        if previous_update_norm > 0:
            return previous_layer_update / previous_update_norm
        return like.new_zeros(layer_width)

    def _apply_server_update(
        self,
        current_state: StateDict,
        aggregate_update: torch.Tensor,
    ) -> StateDict:
        """Restore and apply the flattened server update to the model state."""
        if aggregate_update.numel() != self.flat_update_size:
            raise ValueError(
                "Aggregate update has incompatible size: "
                f"{aggregate_update.numel()} != {self.flat_update_size}"
            )

        next_state: StateDict = {
            name: tensor.detach().clone() for name, tensor in current_state.items()
        }
        cursor = 0
        for spec in self.state_specs:
            update_block = aggregate_update[cursor : cursor + spec.numel].view(
                spec.shape
            )
            cursor += spec.numel

            target_tensor = current_state[spec.name]
            scaled_update = (self.server_step_size * update_block).to(
                target_tensor.device
            )
            next_state[spec.name] = target_tensor - scaled_update
        return next_state

    def _client_update_vector(
        self,
        client_state: StateDict,
        current_state: StateDict,
        device: torch.device,
    ) -> torch.Tensor:
        """Flatten a client's delta from the current global state."""
        chunks = []
        for spec in self.state_specs:
            global_tensor = current_state[spec.name].to(device)
            client_tensor = client_state[spec.name].to(device)
            chunks.append((global_tensor - client_tensor).reshape(-1))
        return torch.cat(chunks)

    @staticmethod
    def _normalize_client_weights(weights: torch.Tensor) -> torch.Tensor:
        """Normalize non-negative weights, using uniform weights if all are zero."""
        if weights.ndim != 1:
            raise ValueError("Client weights must be a 1-dimensional tensor.")
        if weights.numel() == 0:
            raise ValueError("Client weights cannot be empty.")
        if torch.any(weights < 0):
            raise ValueError("Client weights must be non-negative.")

        total_weight = weights.sum()
        if total_weight.item() <= 0:
            return torch.full_like(weights, 1.0 / weights.numel())
        return weights / total_weight

    def _build_layer_group_slices(self, model: torch.nn.Module) -> list[slice]:
        """Build contiguous flattened slices for CRAFT layer groups."""
        normalization_owner_by_module = self._map_norm_to_previous_conv(model)
        layer_group_slices = self._build_contiguous_layer_slices(
            normalization_owner_by_module
        )
        if not layer_group_slices:
            raise ValueError("CRAFT could not build any layer group slices.")
        return layer_group_slices

    def _build_contiguous_layer_slices(
        self,
        normalization_owner_by_module: dict[str, str],
    ) -> list[slice]:
        """Group adjacent flattened tensors by their CRAFT layer-group key."""
        layer_group_slices: list[slice] = []
        offset = 0
        current_group_start = 0
        current_group_key: str | None = None

        for spec in self.state_specs:
            next_group_key = self._layer_group_key(
                spec.name, normalization_owner_by_module
            )
            if current_group_key is None:
                current_group_key = next_group_key
                current_group_start = offset
            elif next_group_key != current_group_key:
                layer_group_slices.append(slice(current_group_start, offset))
                current_group_key = next_group_key
                current_group_start = offset
            offset += spec.numel

        if current_group_key is not None:
            layer_group_slices.append(slice(current_group_start, offset))
        return layer_group_slices

    def _layer_group_key(
        self,
        state_name: str,
        normalization_owner_by_module: dict[str, str],
    ) -> str:
        """Return the layer-group key for a flattened state tensor."""
        if state_name.endswith((".weight", ".bias")):
            module_key = state_name.rsplit(".", 1)[0]
            return normalization_owner_by_module.get(module_key, module_key)
        return state_name

    def _map_norm_to_previous_conv(self, model: torch.nn.Module) -> dict[str, str]:
        """Map normalization modules to the preceding convolution in the same block."""
        norm_types = (torch.nn.GroupNorm, torch.nn.LayerNorm)
        normalization_owner_by_module: dict[str, str] = {}

        def walk(module: torch.nn.Module, prefix: str = "") -> None:
            previous_conv_name: str | None = None
            for child_name, child in module.named_children():
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, torch.nn.Conv2d):
                    previous_conv_name = full_name
                elif isinstance(child, norm_types) and previous_conv_name is not None:
                    normalization_owner_by_module[full_name] = previous_conv_name
                walk(child, full_name)

        walk(model)
        return normalization_owner_by_module


@dataclass(frozen=True)
class _StateTensorSpec:
    """Metadata for flattening and restoring one state tensor."""

    name: str
    shape: tuple[int, ...]
    numel: int
