# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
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
"""Flower command line interface."""


import sys
from typing import Any, TypedDict

import typer
from typer.main import get_command

from flwr.supercore.update_check import warn_if_flwr_update_available
from flwr.supercore.version import package_version

from .app_cmd import publish as app_publish
from .app_cmd import review as app_review
from .build import build
from .chat import chat
from .config import ls as config_list
from .install import install
from .log import log
from .login import login
from .ls import ls
from .new import new
from .pull import pull
from .run import run
from .space import add_supernode as space_add_supernode
from .space import archive as space_archive
from .space import create as space_create
from .space import ls as space_list
from .space import remove_account as space_remove_account
from .space import remove_supernode as space_remove_supernode
from .space.invite import accept as space_invite_accept
from .space.invite import create as space_invite_create
from .space.invite import ls as space_invite_list
from .space.invite import reject as space_invite_reject
from .space.invite import revoke as space_invite_revoke
from .space.simulation_config import simulation_config as space_simulation_config
from .stop import stop
from .supernode import ls as supernode_list
from .supernode import register as supernode_register
from .supernode import unregister as supernode_unregister


class CommandKwargs(TypedDict):
    """Keywords for typer command to make mypy happy."""

    context_settings: dict[str, Any]


ALLOW_EXTRAS: CommandKwargs = {"context_settings": {"allow_extra_args": True}}

app = typer.Typer(
    help=typer.style(
        "flwr is the Flower command line interface.",
        fg=typer.colors.BRIGHT_YELLOW,
        bold=True,
    ),
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

app.command()(new)
app.command()(run)
app.command()(chat)
app.command()(build)
app.command()(install)
app.command(**ALLOW_EXTRAS)(log)
app.command("list", **ALLOW_EXTRAS)(ls)
app.command(hidden=True, **ALLOW_EXTRAS)(ls)
app.command(**ALLOW_EXTRAS)(stop)
app.command(**ALLOW_EXTRAS)(login)
app.command(**ALLOW_EXTRAS)(pull)

# Create supernode command group
supernode_app = typer.Typer(help="Manage SuperNodes")
supernode_app.command(**ALLOW_EXTRAS)(supernode_register)
supernode_app.command(**ALLOW_EXTRAS)(supernode_unregister)
# Make it appear as "list"
supernode_app.command("list", **ALLOW_EXTRAS)(supernode_list)
# Hide "ls" command (left as alias)
supernode_app.command(hidden=True, **ALLOW_EXTRAS)(supernode_list)
app.add_typer(supernode_app, name="supernode")

# Create app command group
app_app = typer.Typer(help="Manage Apps")
app_app.command()(app_review)
app_app.command()(app_publish)
app.add_typer(app_app, name="app")

# Register the Space commands once for both CLI group names.
space_app = typer.Typer(help="Manage Spaces")
# Make it appear as "list"
space_app.command("list", **ALLOW_EXTRAS)(space_list)
# Hide "ls" command (left as alias)
space_app.command(hidden=True, **ALLOW_EXTRAS)(space_list)
space_app.command()(space_archive)
space_app.command()(space_create)
space_app.command("add-supernode")(space_add_supernode)
space_app.command("remove-supernode")(space_remove_supernode)
space_app.command("remove-account")(space_remove_account)
space_app.command("simulation-config")(space_simulation_config)
# Register invitations under both names through the shared Space group.
space_invite_app = typer.Typer(help="Manage Space Invitations")
# Make it appear as "list"
space_invite_app.command("list")(space_invite_list)
# Hide "ls" command (left as alias)
space_invite_app.command(hidden=True)(space_invite_list)
space_invite_app.command()(space_invite_create)
space_invite_app.command()(space_invite_accept)
space_invite_app.command()(space_invite_reject)
space_invite_app.command()(space_invite_revoke)
space_app.add_typer(space_invite_app, name="invite")

app.add_typer(space_app, name="space")
# Keep existing scripts working without advertising the old name in help.
app.add_typer(space_app, name="federation", hidden=True)

# Create config command group
config_app = typer.Typer(help="Manage Configuration")
config_app.command("list")(config_list)
# Hide "ls" command (left as alias)
config_app.command(hidden=True)(config_list)
app.add_typer(config_app, name="config")

typer_click_object = get_command(app)


def _is_json_output_requested(argv: list[str]) -> bool:
    """Return True if the CLI invocation requests machine readable JSON output."""
    for idx in range(len(argv) - 1, -1, -1):
        arg = argv[idx]
        if arg.startswith("--format="):
            return arg.split("=", 1)[1].lower() == "json"
        if arg == "--format" and idx + 1 < len(argv):
            return argv[idx + 1].lower() == "json"
    return False


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(
        None,
        "-V",
        "--version",
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Flower CLI."""
    if not _is_json_output_requested(sys.argv[1:]):
        warn_if_flwr_update_available(process_name="flwr")

    if version:
        typer.secho(f"Flower version: {package_version}", fg="blue")
        raise typer.Exit()


if __name__ == "__main__":
    app()
