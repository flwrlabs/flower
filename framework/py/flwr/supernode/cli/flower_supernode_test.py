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
"""Tests for Flower SuperNode CLI argument parsing."""


import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flwr.common.constant import ISOLATION_MODE_SUBPROCESS
from flwr.supercore.constant import SUPERLINK_DEFAULT_CLIENT_ADDRESS
from flwr.supercore.version import package_version

from .flower_supernode import (
    _parse_args_run_supernode,
    _parse_supernode_lifespan_config,
)

flower_supernode_module = importlib.import_module("flwr.supernode.cli.flower_supernode")


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_parse_supernode_version_flag(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The version flags should print the package version and exit."""
    with pytest.raises(SystemExit) as exc_info:
        _parse_args_run_supernode().parse_args([flag])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"Flower version: {package_version}\n"


def test_parse_supernode_tls_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """SuperNode should parse TLS args for its Runtime API."""
    monkeypatch.setenv("HOME", "/home/flower")
    args = _parse_args_run_supernode().parse_args(
        [
            "--ssl-certfile",
            "~/cert.pem",
            "--ssl-keyfile",
            "~/key.pem",
            "--ssl-ca-certfile",
            "~/ca.pem",
        ]
    )

    assert args.ssl_certfile == "/home/flower/cert.pem"
    assert args.ssl_keyfile == "/home/flower/key.pem"
    assert args.ssl_ca_certfile == "/home/flower/ca.pem"


def test_parse_supernode_deprecated_appio_tls_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deprecated AppIO TLS args should warn and map to the new destinations."""
    monkeypatch.setenv("HOME", "/home/flower")
    log = Mock()
    monkeypatch.setattr(flower_supernode_module, "log", log)

    args = _parse_args_run_supernode().parse_args(
        [
            "--appio-ssl-certfile",
            "~/cert.pem",
            "--appio-ssl-keyfile",
            "~/key.pem",
            "--appio-ssl-ca-certfile",
            "~/ca.pem",
        ]
    )

    assert args.ssl_certfile == "/home/flower/cert.pem"
    assert args.ssl_keyfile == "/home/flower/key.pem"
    assert args.ssl_ca_certfile == "/home/flower/ca.pem"
    assert log.call_count == 3
    assert all("deprecated" in call.args[1] for call in log.call_args_list)


def test_dataset_config_requires_secure_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never enable dataset credentials on an unauthenticated executor."""
    monkeypatch.setattr(
        sys, "argv", ["flower-supernode", "--insecure", "--dataset-config", "site.toml"]
    )
    with pytest.raises(SystemExit) as exc:
        _parse_supernode_lifespan_config()
    assert exc.value.code == 2


def test_parse_supernode_lifespan_config_returns_final_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SuperNode CLI parsing should return the final lifespan config."""
    monkeypatch.setattr(sys, "argv", ["flower-supernode", "--insecure"])

    config = _parse_supernode_lifespan_config()

    assert config.server_address == SUPERLINK_DEFAULT_CLIENT_ADDRESS
    assert config.root_certificates is None
    assert config.insecure is True
    assert config.authentication_keys is None
    assert config.max_retries is None
    assert config.max_wait_time is None
    assert not config.node_config
    assert config.isolation == ISOLATION_MODE_SUBPROCESS
    assert config.host == flower_supernode_module.UVICORN_DEFAULT_HOST
    assert config.port == flower_supernode_module.SUPERNODE_UVICORN_DEFAULT_PORT
    assert config.runtime_certificates is None
    assert config.runtime_root_certificates_path is None
    assert config.trusted_entities is None
    assert config.superexec_auth_secret is None
    assert config.runtime_dependency_install is False


@pytest.mark.parametrize("flag", ["--grpc-rere", "--grpc-adapter"])
def test_parse_supernode_rejects_grpc_transport_flags(flag: str) -> None:
    """SuperNode no longer accepts gRPC Fleet transports."""
    with pytest.raises(SystemExit):
        _parse_args_run_supernode().parse_args([flag])


def test_parse_supernode_lifespan_config_preserves_tls_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SuperNode lifespan config should preserve Runtime API TLS args."""
    runtime_certificates = (b"appio-ca", b"appio-cert", b"appio-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flower-supernode",
            "--insecure",
            "--ssl-certfile",
            "cert.pem",
            "--ssl-keyfile",
            "key.pem",
            "--ssl-ca-certfile",
            "ca.pem",
        ],
    )
    obtain_certificates = Mock(return_value=runtime_certificates)
    monkeypatch.setattr(
        flower_supernode_module,
        "try_obtain_server_certificates",
        obtain_certificates,
    )

    config = _parse_supernode_lifespan_config()

    assert config.runtime_certificates == runtime_certificates
    assert config.runtime_root_certificates_path == "ca.pem"
    obtain_certificates.assert_called_once()


def test_flower_supernode_checks_for_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SuperNode should run the startup update check before parsing arguments."""

    class _SentinelError(Exception):
        pass

    class _Parser:
        def parse_args(self) -> SimpleNamespace:
            """Return parsed arguments for the test path."""
            return SimpleNamespace()

    def _parse_args() -> _Parser:
        return _Parser()

    captured: list[str] = []

    def _raise_sentinel(process_name: str | None = None) -> None:
        captured.append("update")
        if process_name is not None:
            captured.append(process_name)
        raise _SentinelError()

    def _unexpected_parse_args() -> _Parser:
        captured.append("parse")
        return _parse_args()

    monkeypatch.setattr(
        flower_supernode_module, "_parse_args_run_supernode", _unexpected_parse_args
    )
    monkeypatch.setattr(
        flower_supernode_module, "warn_if_flwr_update_available", _raise_sentinel
    )

    with pytest.raises(_SentinelError):
        flower_supernode_module.flower_supernode()

    assert captured == ["update", "flower-supernode"]


def test_flower_supernode_injects_state_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """SuperNode should pass its state factory into the internal startup path."""
    config = Mock()
    config.host = "127.0.0.1"
    config.dataset_config = tmp_path / "active.toml"
    config.dataset_config.symlink_to(tmp_path / "policy-v1.toml")
    config.port = 8000
    objectstore_factory = Mock()
    state_factory = Mock()
    start_client_internal = Mock()
    add_exit_handler = Mock()

    monkeypatch.setattr(
        flower_supernode_module, "warn_if_flwr_update_available", Mock()
    )
    monkeypatch.setattr(flower_supernode_module, "event", Mock())
    monkeypatch.setattr(
        flower_supernode_module,
        "_parse_supernode_lifespan_config",
        Mock(return_value=config),
    )
    monkeypatch.setattr(
        flower_supernode_module,
        "ObjectStoreFactory",
        Mock(return_value=objectstore_factory),
    )
    node_state_factory = Mock(return_value=state_factory)
    monkeypatch.setattr(flower_supernode_module, "NodeStateFactory", node_state_factory)
    monkeypatch.setattr(
        flower_supernode_module, "start_client_internal", start_client_internal
    )
    monkeypatch.setattr(flower_supernode_module, "add_exit_handler", add_exit_handler)
    http_server = Mock()
    http_thread = Mock()
    http_thread.is_alive.return_value = True
    monkeypatch.setattr(
        flower_supernode_module,
        "_start_supernode_http_api",
        Mock(return_value=(http_server, http_thread)),
    )

    flower_supernode_module.flower_supernode()

    # Follow policy rotations at open time, even if the target changes after startup.
    assert state_factory.state().dataset_config == config.dataset_config
    node_state_factory.assert_called_once_with(objectstore_factory=objectstore_factory)
    assert start_client_internal.call_args.kwargs["state_factory"] is state_factory
    add_exit_handler.assert_called_once()
    exit_handler = add_exit_handler.call_args.args[0]
    exit_handler()
    assert http_server.should_exit is True
    http_thread.join.assert_called_once_with(
        timeout=flower_supernode_module.HTTP_SERVER_SHUTDOWN_TIMEOUT
    )
    assert http_server.force_exit is True
