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
"""Constants for CLI commands."""


import os

# General help message for config overrides
CONFIG_HELP_MESSAGE = (
    "Override {0} values using one of the following formats:\n\n"
    "--{1} '<k1>=<v1> <k2>=<v2>' | --{1} '<k1>=<v1>' --{1} '<k2>=<v2>'{2}\n\n"
    "When providing key-value pairs, values can be of any type supported by TOML "
    "(e.g., bool, int, float, string).{3}"
)

# The help message for `--run-config` option
RUN_CONFIG_HELP_MESSAGE = CONFIG_HELP_MESSAGE.format(
    "run configuration",
    "run-config",
    " | --run-config <path/to/your/toml>",
    "The specified keys (<k1> and <k2> in the example) must exist in the "
    "run configuration under the `[tool.flwr.app.config]` section of "
    "`pyproject.toml` to be overridden. Alternatively, provide a TOML file "
    "containing key-value pair overrides.",
)

# Keep the original option metadata for commands that ignore this legacy flag.
FEDERATION_CONFIG_HELP_MESSAGE = CONFIG_HELP_MESSAGE.format(
    "federation configuration",
    "federation-config",
    "",
    "",
)

# Show the preferred spelling in simulation override examples for flwr run.
SPACE_CONFIG_HELP_MESSAGE = CONFIG_HELP_MESSAGE.format(
    "space configuration",
    "space-config",
    "",
    "",
)

# Constants for `flwr chat`
CHAT_DEFAULT_FEDERATION_NAME = "personal"
CHAT_SUPERGRID_CONNECTION_NAME = "supergrid"
CHAT_HELP_COMMAND = "/help"
CHAT_EXIT_COMMAND = "/quit"
CHAT_NEW_COMMAND = "/new"
CHAT_LOAD_COMMAND = "/load"
CHAT_SPACE_COMMAND = "/space"
# Keep the old spelling available for typed commands and space ID completion.
CHAT_SPACE_COMMANDS = (CHAT_SPACE_COMMAND, "/federation")
CHAT_CONNECTOR_COMMAND = "/connector"
CHAT_HISTORY_COMMAND = "/history"
CHAT_COMMANDS = {
    CHAT_HELP_COMMAND: "Show available commands.",
    CHAT_NEW_COMMAND: "Start a new conversation.",
    CHAT_LOAD_COMMAND: "Build and select a local AgentApp.",
    CHAT_SPACE_COMMAND: "Select a space.",
    CHAT_CONNECTOR_COMMAND: "Select or clear connectors.",
    CHAT_HISTORY_COMMAND: "Show or continue conversation history.",
    CHAT_EXIT_COMMAND: "Exit Flower Chat.",
}
CHAT_REASONING_DELTA_EVENT = "response.reasoning_summary_text.delta"
CHAT_TEXT_DELTA_EVENT = "response.output_text.delta"
CHAT_TOOL_CALL_STARTED_EVENT = "response.tool_call.started"
CHAT_TOOL_CALL_COMPLETED_EVENT = "response.tool_call.completed"
CHAT_WEB_SEARCH_CONNECTOR_REF = "web_search"
CHAT_TERMINAL_EVENTS = {"response.completed", "response.incomplete"}
CHAT_FAILURE_EVENTS = {"error", "response.failed"}
CHAT_USER_PROMPT = "❯ "
CHAT_APP_STYLE = {
    "user.prompt": "bold #ffffff bg:#404040",
    "user.message": "#ffffff bg:#404040",
    "agent.prompt": "bold #dc8400",
    "agent.name": "bold #111827 bg:#dc8400",
    "agent.separator": "#dc8400",
    "prompt.background": "fg:#ffffff bg:#404040",
    "content": "noinherit",
    "details.header": "bold #dc8400 bg:#292929",
    "details.body": "#d1d5db",
    "history.selected": "#ffffff bg:#dc8400",
    "status": "#dc8400",
    "completion-menu": "fg:#ffffff bg:#404040",
    "completion-menu.completion": "fg:#ffffff bg:#404040",
    "completion-menu.completion.current": "#ffffff bg:#dc8400 noreverse",
    "notice": "bold #111827 bg:#dc8400",
    "error": "bold ansibrightred",
    "logo": "bold #dc8400",
    "welcome": "bold #dc8400",
}
CHAT_AGENT_NAME = "Flower Agent"
CHAT_EXPERIMENTAL_WARNING = "Note: `flwr chat` is experimental and subject to change."
CHAT_WELCOME_MESSAGE = "Welcome to the Flower Chat"
CHAT_EXIT_HINT = f"Type {CHAT_EXIT_COMMAND} or press Ctrl-C to leave."
CHAT_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
CHAT_FLOWER_LOGO = r"""
███████╗██╗      ██████╗ ██╗    ██╗███████╗██████╗
██╔════╝██║     ██╔═══██╗██║    ██║██╔════╝██╔══██╗
█████╗  ██║     ██║   ██║██║ █╗ ██║█████╗  ██████╔╝
██╔══╝  ██║     ██║   ██║██║███╗██║██╔══╝  ██╔══██╗
██║     ███████╗╚██████╔╝╚███╔███╔╝███████╗██║  ██║
╚═╝     ╚══════╝ ╚═════╝  ╚══╝╚══╝ ╚══════╝╚═╝  ╚═╝
""".strip(
    "\n"
)


class SuperLinkConnectionTomlKey:
    """TOML keys for SuperLink connection configuration."""

    SUPERLINK = "superlink"
    DEFAULT = "default"
    ADDRESS = "address"
    ROOT_CERTIFICATES = "root-certificates"
    INSECURE = "insecure"
    FEDERATION = "federation"
    OPTIONS = "options"


class SuperLinkSimulationOptionsTomlKey:
    """TOML keys for SuperLinkSimulationOptions."""

    NUM_SUPERNODES = "num-supernodes"
    BACKEND = "backend"
    VERBOSE = "verbose"


class SimulationClientResourcesTomlKey:
    """TOML keys for SimulationClientResources."""

    NUM_CPUS = "num-cpus"
    NUM_GPUS = "num-gpus"


class SimulationInitArgsTomlKey:
    """TOML keys for SimulationInitArgs."""

    NUM_CPUS = "num-cpus"
    NUM_GPUS = "num-gpus"
    LOGGING_LEVEL = "logging-level"
    LOG_TO_DRIVER = "log-to-driver"


class SimulationBackendConfigTomlKey:
    """TOML keys for SimulationBackendConfig."""

    CLIENT_RESOURCES = "client-resources"
    INIT_ARGS = "init-args"
    NAME = "name"


# Local SuperLink configuration
LOCAL_SUPERLINK_ADDRESS_MAGIC_VALUE = ":local:"
LOCAL_SUPERLINK_ADDRESS_MAGIC_VALUE_IN_MEMORY = ":local-in-memory:"
LOCAL_SUPERLINK_HTTP_API_PORT = os.environ.get(
    "FLWR_LOCAL_SUPERLINK_HTTP_API_PORT", "39091"
)
LOCAL_SUPERLINK_STARTUP_TIMEOUT = 15.0
CONTROL_API_PROBE_TIMEOUT = 0.4
CONTROL_API_PROBE_INTERVAL = 0.2

# CLI connection configuration file name
FLOWER_CONFIG_FILE = "config.toml"
LEGACY_SUPERGRID_ADDRESS = "supergrid.flower.ai"
SUPERGRID_HTTP_ADDRESS = "api.flower.ai"

# The default configuration for the Flower config file
DEFAULT_FLOWER_CONFIG_TOML = f"""[superlink]
default = "local"

[superlink.supergrid]
address = "{SUPERGRID_HTTP_ADDRESS}"

[superlink.local]
address = "{LOCAL_SUPERLINK_ADDRESS_MAGIC_VALUE}"
"""

# Keys for storing account auth credentials in the credential store
AUTHN_TYPE_STORE_KEY = "flower.account-auth.%s.authn-type"
ACCESS_TOKEN_STORE_KEY = "flower.account-auth.%s.oidc-access-token"
REFRESH_TOKEN_STORE_KEY = "flower.account-auth.%s.oidc-refresh-token"
