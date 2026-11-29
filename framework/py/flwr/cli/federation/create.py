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
"""Flower command line interface `federation create` command."""


import re
from typing import Annotated, Literal

import click
import typer

from flwr.cli.config_migration import migrate
from flwr.cli.flower_config import read_superlink_connection
from flwr.common.constant import CliOutputFormat
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    CreateFederationRequest,
    CreateFederationResponse,
)
from flwr.supercore.control import ControlHttpClient

from ..utils import (
    cli_output_handler,
    flwr_cli_exc_handler,
    init_http_client_from_connection,
    print_json_to_stdout,
    validate_federation_name,
)


def create(  # pylint: disable=R0914, R0913, R0917, R0912
    ctx: typer.Context,
    federation_name: Annotated[
        str,
        typer.Argument(help="Federation name or explicit @namespace/name."),
    ],
    superlink: Annotated[
        str | None,
        typer.Argument(help="Name of the SuperLink connection."),
    ] = None,
    output_format: Annotated[
        Literal["default", "json"],
        typer.Option(
            "--format",
            case_sensitive=False,
            help="Format output using 'default' view or 'json'",
        ),
    ] = CliOutputFormat.DEFAULT,
    description: Annotated[
        str | None,
        typer.Option(
            "--description",
            case_sensitive=False,
            help="Description of the federation.",
        ),
    ] = None,
    simulation: Annotated[
        bool,
        typer.Option(
            "--simulation",
            help="Create this federation for simulation use.",
            is_flag=True,
        ),
    ] = False,
) -> None:
    """Create a new federation."""
    with cli_output_handler(output_format=output_format) as is_json:
        # Migrate legacy usage if any
        migrate(superlink, args=ctx.args)

        # Separate the namespace so the same rule can validate the short name.
        handle = None
        if selector := re.fullmatch(r"@([A-Za-z0-9_-]+)/([^/]+)", federation_name):
            handle, federation_name = selector.groups()

        # Apply the same name rule as SuperLink before contacting a server.
        valid, error = validate_federation_name(federation_name)
        if not valid:
            raise click.ClickException(f"Invalid federation name. {error}")

        # Read superlink connection configuration
        superlink_connection = read_superlink_connection(superlink)
        control_client = None

        try:
            control_client = init_http_client_from_connection(superlink_connection)

            request = CreateFederationRequest(
                federation_name=federation_name,
                description=description if description else "",
                simulation=simulation,
                handle=handle,
            )
            _create_federation(stub=control_client, request=request, is_json=is_json)

        finally:
            if control_client:
                control_client.close()


def _create_federation(  # pylint: disable=W0613
    stub: ControlHttpClient, request: CreateFederationRequest, is_json: bool
) -> None:
    """Create a federation."""
    with flwr_cli_exc_handler():
        response: CreateFederationResponse = stub.CreateFederation(request)

    fed_id = response.federation.name
    # Older SuperLinks may ignore the handle and create in the personal namespace.
    if request.HasField("handle"):
        expected_id = f"@{request.handle}/{request.federation_name}"
        if fed_id != expected_id:
            # The output handler includes stderr in JSON errors and preserves Exit.
            click.echo(
                f"Expected federation '{expected_id}', "
                f"but SuperLink returned '{fed_id}'.",
                err=True,
            )
            raise typer.Exit(code=1)

    if fed_id:
        if is_json:
            print_json_to_stdout({"success": True, "federation-id": fed_id})
        else:
            click.echo(f"✅ Federation '{fed_id}' created successfully.")
    else:
        raise click.ClickException("Federation couldn't be created.")
