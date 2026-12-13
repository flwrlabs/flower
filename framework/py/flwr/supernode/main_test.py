# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for SuperNode FastAPI application construction."""


from pathlib import Path

import pytest
from fastapi.routing import iter_route_contexts

from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supernode.nodestate import NodeStateFactory

from .main import create_app


def test_create_app_mounts_health_without_readiness() -> None:
    """Expose the shared health route without a SuperNode readiness route."""
    app = create_app()
    paths = {
        route_context.path_format
        for route_context in iter_route_contexts(app.routes)
        if route_context.path_format is not None
    }

    assert "/health" in paths
    assert "/ready" not in paths


def test_protect_dataset_task_acquisition(tmp_path: Path) -> None:
    """Embedded servers must require authenticated task acquisition."""
    factory = NodeStateFactory(ObjectStoreFactory())
    factory.state().dataset_config = tmp_path / "site.toml"
    with pytest.raises(ValueError, match="SuperExec authentication"):
        create_app(factory)
