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
"""Federation selection helpers for Flower Chat."""

from collections.abc import Iterable

import click
from prompt_toolkit.completion import Completion

from flwr.proto.federation_pb2 import Federation  # pylint: disable=E0611


def complete_federations(
    query: str, federations: list[Federation]
) -> Iterable[Completion]:
    """Yield federations matching a completion query."""
    name_width = max((len(federation.name) for federation in federations), default=0)
    for federation in federations:
        if federation.name.lower().startswith(query.lower()):
            yield Completion(
                federation.name,
                start_position=-len(query),
                display=(
                    f"{federation.name:<{name_width}}        {federation.description}"
                ),
                selected_style="#ffffff bg:#dc8400 noreverse",
            )


def select_federation(space_id: str, federations: list[Federation]) -> str:
    """Validate the selected space ID against the available spaces."""
    if space_id not in {federation.name for federation in federations}:
        raise click.ClickException(f"Unknown space: {space_id}")
    return space_id
