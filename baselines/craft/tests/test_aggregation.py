"""Tests for the CRAFT server-side model update."""

import torch

from craft.aggregation import CRAFT


def test_aggregate_projects_conflicting_client_updates() -> None:
    """Apply the sample-weighted projection and server learning rate."""
    model = torch.nn.Linear(2, 1, bias=False)
    craft = CRAFT(model, server_lr=0.5)
    global_state = {"weight": torch.tensor([[1.0, 2.0]])}
    client_states = [
        {"weight": torch.tensor([[-1.0, 2.0]])},
        {"weight": torch.tensor([[4.0, -2.0]])},
    ]

    result = craft.aggregate(global_state, client_states, sample_counts=[1, 3])

    # The normalized updates (1, 0) and (-0.6, 0.8) must align with the
    # projection by 0.25 and 0.75, so its coordinates are (0.25, 1.125).
    torch.testing.assert_close(result["weight"], torch.tensor([[0.875, 1.4375]]))


def test_aggregate_keeps_global_weights_when_all_client_updates_are_zero() -> None:
    """Preserve the global model when neither client changes it."""
    model = torch.nn.Linear(2, 1, bias=False)
    craft = CRAFT(model, server_lr=0.5)
    global_state = {"weight": torch.tensor([[1.0, 2.0]])}

    result = craft.aggregate(global_state, [global_state] * 2, sample_counts=[1, 3])

    torch.testing.assert_close(result["weight"], global_state["weight"])
