"""Tests for CRAFT simulation startup."""

from unittest.mock import Mock

import pytest
from flwr.app import ConfigRecord
from flwr.serverapp import Grid

from craft import server_app


@pytest.mark.parametrize("configured_count", [0, 3])
def test_discovery_waits_for_staggered_registration(
    configured_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the full population even when the first snapshot is incomplete."""
    grid = Mock(spec=Grid)
    grid.get_node_ids.side_effect = [(91,), (91, 29), (91, 29, 68)]
    monkeypatch.setattr(server_app, "sleep", Mock())
    configs = {
        node: ConfigRecord({"partition-id": partition, "num-partitions": 3})
        for partition, node in enumerate((91, 29, 68))
    }
    query = Mock(
        side_effect=lambda grid, nodes, deadline: {n: configs[n] for n in nodes}
    )
    monkeypatch.setattr(server_app, "_query_partitions", query)

    assert server_app._discover_partitions(grid, configured_count) == {
        0: 91,
        1: 29,
        2: 68,
    }
    expected_batches = [[91], [91, 29, 68]] if configured_count == 0 else [[91, 29, 68]]
    assert [call.args[1] for call in query.call_args_list] == expected_batches


def test_discovery_times_out_with_partial_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail with both counts when the remaining nodes never show up."""
    grid = Mock(spec=Grid)
    grid.get_node_ids.return_value = (91,)
    monkeypatch.setattr(server_app, "monotonic", Mock(side_effect=[0.0, 300.0]))
    with pytest.raises(TimeoutError, match="Expected 3 SuperNodes, but only 1"):
        server_app._discover_partitions(grid, 3)


def test_discovery_rejects_mismatched_declared_population(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a too-small configured count even when the snapshot matches it."""
    grid = Mock(spec=Grid)
    grid.get_node_ids.return_value = (91,)
    config = ConfigRecord({"partition-id": 0, "num-partitions": 3})
    monkeypatch.setattr(
        server_app, "_query_partitions", Mock(return_value={91: config})
    )
    with pytest.raises(ValueError, match="simulation population differs"):
        server_app._discover_partitions(grid, 1)
