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
"""Tests for the Flower CLI login command."""

import json
from functools import partial
from unittest.mock import Mock, call, patch

import httpx
import pytest
from typer.testing import CliRunner

from flwr.cli.app import app
from flwr.cli.login.signup import _valid_web_signup_url
from flwr.cli.typing import SuperLinkConnection
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    GetLoginDetailsResponse,
    RefreshAuthTokensRequest,
    RefreshAuthTokensResponse,
)
from flwr.supercore.auth.typing import AccountAuthCredentials, AccountAuthLoginDetails


def test_login_uses_control_http_client() -> None:
    """Use one HTTP client for login details and token polling."""
    connection = SuperLinkConnection(
        name="remote",
        address="control.example:443",
        root_certificates="/ca.pem",
    )
    response = GetLoginDetailsResponse(
        authn_type="oidc",
        device_code="device-code",
        verification_uri="https://identity.example/device",
        user_code="ABCD-EFGH",
        expires_in=300,
        interval=5,
    )
    credentials = AccountAuthCredentials("access-token", "refresh-token")
    client = Mock()
    client.GetLoginDetails.return_value = response
    auth_plugin = Mock()
    auth_plugin.login.return_value = credentials

    with (
        patch("flwr.cli.app.warn_if_flwr_update_available"),
        patch("flwr.cli.login.login.migrate"),
        patch(
            "flwr.cli.login.login.read_superlink_connection",
            return_value=connection,
        ),
        patch(
            "flwr.cli.login.login.init_http_client_from_connection",
            return_value=client,
        ) as init_client,
        patch(
            "flwr.cli.login.login.load_cli_auth_plugin_from_connection",
            return_value=auth_plugin,
        ),
        patch("flwr.cli.login.login.typer.secho"),
        patch("flwr.cli.login.login.complete_signup") as signup,
        patch("flwr.cli.login.login.wait_for_web_signup") as web_signup,
    ):
        result = CliRunner().invoke(app, ["login", "remote"])

    assert result.exit_code == 0
    init_client.assert_called_once()
    assert init_client.call_args.args[0] == connection
    auth_plugin.login.assert_called_once_with(
        AccountAuthLoginDetails(
            authn_type="oidc",
            device_code="device-code",
            verification_uri_complete="",
            expires_in=300,
            interval=5,
            verification_uri="https://identity.example/device",
            user_code="ABCD-EFGH",
        ),
        client,
    )
    auth_plugin.store_tokens.assert_called_once_with(credentials)
    client.close.assert_called_once_with()
    signup.assert_not_called()
    web_signup.assert_not_called()


@pytest.mark.parametrize(
    ("replies", "input_text", "expected_error"),
    [
        ([(200, "alice")], None, None),
        (
            [
                (200, None),
                (409, None),
                (422, "Use at least five characters."),
                (422, None),
                (200, "alice"),
            ],
            "taken\ncsng\ninvalid!\nalice\n",
            None,
        ),
        ([(200, None)], None, "interactive terminal"),
        ([(403, None)], "", "SuperLink denied signup"),
        ([(307, None)], "", "HTTP 307"),
        ([(401, None), (200, "alice")], None, None),
        (
            [(200, None), (401, None), (200, "alice")],
            "alice\n",
            None,
        ),
        (
            [(200, None), (401, None), (401, None)],
            "alice\n",
            "SuperLink denied signup",
        ),
    ],
)
def test_login_completes_advertised_signup(
    replies: list[tuple[int, str | None]],
    input_text: str | None,
    expected_error: str | None,
) -> None:
    """Complete signup before storing credentials, using only the configured origin."""
    connection = SuperLinkConnection(name="remote", address="control.example:8443")
    credentials = AccountAuthCredentials("access-token", "refresh-token")
    control_client = Mock()
    control_client.GetLoginDetails.return_value = GetLoginDetailsResponse(
        authn_type="oidc", supports_cli_signup=True
    )
    refreshed = AccountAuthCredentials("new-access-token", "new-refresh-token")
    control_client.RefreshAuthTokens.return_value = RefreshAuthTokensResponse(
        access_token=refreshed.access_token, refresh_token=refreshed.refresh_token
    )
    auth_plugin = Mock()
    auth_plugin.login.return_value = credentials
    expected_responses = iter(replies)
    requests: list[tuple[str, dict[str, str] | None]] = []
    retry_at = next(
        (index + 1 for index, (status, _) in enumerate(replies) if status == 401),
        None,
    )

    def send(request: httpx.Request) -> httpx.Response:
        resource = {"GET": "handle", "POST": "signup"}[request.method]
        assert request.url == f"https://control.example:8443/v1/user/{resource}"
        expected = (
            refreshed
            if retry_at is not None and len(requests) >= retry_at
            else credentials
        )
        assert request.headers["Authorization"] == f"Bearer {expected.access_token}"
        auth_plugin.store_tokens.assert_not_called()
        payload = json.loads(request.content) if request.content else None
        requests.append((request.method, payload))
        status, value = next(expected_responses)
        headers = {"Location": "https://other.example/v1/user/signup"}
        if status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        return httpx.Response(
            status,
            json={"detail": value} if status == 422 else {"handle": value},
            headers=headers,
        )

    with (
        patch("flwr.cli.app.warn_if_flwr_update_available"),
        patch("flwr.cli.login.login.migrate"),
        patch(
            "flwr.cli.login.login.read_superlink_connection",
            return_value=connection,
        ),
        patch(
            "flwr.cli.login.login.init_http_client_from_connection",
            return_value=control_client,
        ),
        patch(
            "flwr.cli.login.login.load_cli_auth_plugin_from_connection",
            return_value=auth_plugin,
        ),
        patch(
            "flwr.cli.login.signup.httpx.Client",
            side_effect=partial(httpx.Client, transport=httpx.MockTransport(send)),
        ),
        patch("flwr.cli.login.signup.sys") as signup_sys,
    ):
        signup_sys.stdin.isatty.return_value = input_text is not None
        signup_sys.stdout.isatty.return_value = input_text is not None
        result = CliRunner().invoke(app, ["login", "remote"], input=input_text)

    expected_requests = [
        ("GET", None),
        *[("POST", {"handle": handle}) for handle in (input_text or "").splitlines()],
    ]
    if retry_at is not None:
        expected_requests.insert(retry_at, expected_requests[retry_at - 1])
        control_client.RefreshAuthTokens.assert_called_once_with(
            RefreshAuthTokensRequest(refresh_token=credentials.refresh_token)
        )
    else:
        control_client.RefreshAuthTokens.assert_not_called()
    assert all(
        (detail or "That handle is invalid. Choose another.") in result.output
        for status, detail in replies
        if status == 422
    )
    assert requests == expected_requests
    if expected_error:
        assert result.exit_code == 1
        assert expected_error in result.output
        auth_plugin.store_tokens.assert_not_called()
    else:
        assert result.exit_code == 0
        assert "Login successful" in result.output
        auth_plugin.store_tokens.assert_called_once_with(
            refreshed if retry_at is not None else credentials
        )


@pytest.mark.parametrize(
    ("replies", "timeout", "expected_output"),
    [
        ([True], 300, "Login successful"),
        ([401, True], 300, "Login successful"),
        ([401, 410], 300, "HTTP 410"),
        ([False, 401, True], 300, "Login successful"),
        ([False, 401, None], 300, "Stopped waiting for signup"),
        ([False, False, True], 4, "Login successful"),
        ([False, False, False], 4, "Timed out waiting for signup"),
        ([307], 300, "HTTP 307"),
        (["false"], 300, "invalid signup response"),
    ],
)
def test_login_waits_for_advertised_browser_signup(
    replies: list[bool | int | str | None], timeout: int, expected_output: str
) -> None:
    """Use the SuperLink for status checks and save tokens before waiting."""
    web_signup_url = "https://signup.example/start"
    connection = SuperLinkConnection(name="remote", address="control.example:8443")
    credentials = AccountAuthCredentials("access-token", "refresh-token")
    refreshed = AccountAuthCredentials("new-access-token", "new-refresh-token")
    control_client = Mock()
    control_client.GetLoginDetails.return_value = GetLoginDetailsResponse(
        authn_type="oidc", web_signup_url=web_signup_url
    )
    control_client.RefreshAuthTokens.return_value = RefreshAuthTokensResponse(
        access_token=refreshed.access_token, refresh_token=refreshed.refresh_token
    )
    auth_plugin = Mock()
    auth_plugin.login.return_value = credentials
    scanned: list[bool | int | str | None] = []

    def send(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url == "https://control.example:8443/v1/user/signup/status"
        expected = refreshed if 401 in scanned else credentials
        assert auth_plugin.store_tokens.call_args == (
            call(expected) if False in scanned else None
        )
        assert request.headers["Authorization"] == f"Bearer {expected.access_token}"
        reply = replies[len(scanned)]
        scanned.append(reply)
        if reply is None:
            raise KeyboardInterrupt
        if reply == 401:
            return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})
        if reply == 410:
            return httpx.Response(410)
        if reply == 307:
            return httpx.Response(307, headers={"Location": web_signup_url})
        return httpx.Response(200, json={"complete": reply})

    with (
        patch("flwr.cli.app.warn_if_flwr_update_available"),
        patch("flwr.cli.login.login.migrate"),
        patch(
            "flwr.cli.login.login.read_superlink_connection", return_value=connection
        ),
        patch(
            "flwr.cli.login.login.init_http_client_from_connection",
            return_value=control_client,
        ),
        patch(
            "flwr.cli.login.login.load_cli_auth_plugin_from_connection",
            return_value=auth_plugin,
        ),
        patch(
            "flwr.cli.login.signup.httpx.Client",
            side_effect=partial(httpx.Client, transport=httpx.MockTransport(send)),
        ),
        patch("flwr.cli.login.signup.webbrowser.open", return_value=False) as open_url,
        patch("flwr.cli.login.signup.time") as clock,
        patch("flwr.cli.login.signup._SIGNUP_TIMEOUT", timeout),
    ):
        clock.monotonic.side_effect = lambda: sum(
            c.args[0] for c in clock.sleep.call_args_list
        )
        result = CliRunner().invoke(app, ["login", "remote"])

    assert scanned == replies
    assert expected_output in result.output
    success = expected_output == "Login successful"
    assert result.exit_code == (0 if success else 1)
    assert ("Login successful" in result.output) == success
    if replies[0] is False:
        assert "Device approved" in result.output
        assert "using the same sign-in" in result.output
        assert web_signup_url in result.output
        open_url.assert_called_once_with(web_signup_url)
        if not success:
            assert "Finish signup in your browser" in result.output
    else:
        open_url.assert_not_called()

    assert control_client.RefreshAuthTokens.call_args_list == (
        [call(RefreshAuthTokensRequest(refresh_token=credentials.refresh_token))]
        if 401 in replies
        else []
    )
    if replies[0] is False and 401 in replies:
        assert auth_plugin.store_tokens.call_args_list == [
            call(credentials),
            call(refreshed),
        ]
    elif success or replies[0] is False:
        auth_plugin.store_tokens.assert_called_once_with(
            refreshed if 401 in replies else credentials
        )
    else:
        auth_plugin.store_tokens.assert_not_called()


@pytest.mark.parametrize(
    ("url", "valid"),
    [
        ("https://signup.example/start", True),
        ("http://localhost:3000/start", True),
        ("http://127.0.0.1:3000/start", True),
        ("http://[::1]:3000/start", True),
        ("http://signup.example/start", False),
        ("http://localhost.signup.example/start", False),
        ("https://user:password@signup.example/start", False),
        ("http://signup.example\\@localhost/start", False),
        ("https://signup.example/\nstart", False),
        ("file:///start", False),
    ],
)
def test_web_signup_url_requires_https_or_loopback(url: str, valid: bool) -> None:
    """Accept web signup links with a supported scheme and no user info."""
    assert _valid_web_signup_url(url) is valid
