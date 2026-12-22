"""Runs each official SDK against a local stand-in for its vendor's HTTP API.

This checks what actually goes over the wire and how replies are read, without keys or cost.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from dotenv import load_dotenv

from annual_report_qa.config import PROVIDERS, ConfigurationError, Settings
from annual_report_qa.llm import LLMError, create_provider

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


def openai_reply(text, stop="stop"):
    message = {"role": "assistant", "content": text, "refusal": None}
    choice = {"index": 0, "message": message, "finish_reason": stop}
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}


def anthropic_reply(text, stop="end_turn"):
    return {
        "id": "x",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def gemini_reply(text, stop="STOP"):
    content = {"role": "model", "parts": [{"text": text}]}
    return {"candidates": [{"content": content, "finishReason": stop}]}


REPLIES = {"openai": openai_reply, "anthropic": anthropic_reply, "gemini": gemini_reply}
TRUNCATED = {"openai": "length", "anthropic": "max_tokens", "gemini": "MAX_TOKENS"}


@pytest.fixture
def api():
    """A server that records requests and returns whatever `api.reply` holds."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.path, body))
            payload = json.dumps(server.reply).encode()
            self.send_response(server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("x-should-retry", "false")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.status, server.reply = [], 200, {}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def provider_for(name, api):
    base_url = f"http://127.0.0.1:{api.server_port}"
    settings = Settings(provider=name, model="test-model", api_key="secret-key", base_url=base_url)
    return create_provider(settings)


def generate(provider):
    return provider.generate_json(system="SYSTEM TEXT", prompt="PROMPT TEXT", schema=SCHEMA)


@pytest.mark.parametrize("name", PROVIDERS)
def test_round_trip(name, api):
    api.reply = REPLIES[name]('{"ok": true}')
    assert json.loads(generate(provider_for(name, api))) == {"ok": True}
    [(path, body)] = api.requests
    sent = json.dumps(body)
    assert "SYSTEM TEXT" in sent and "PROMPT TEXT" in sent
    assert "additionalProperties" in sent  # the vendor enforces the schema
    assert "test-model" in sent + path


@pytest.mark.parametrize("name", PROVIDERS)
def test_truncated_reply_is_an_error(name, api):
    api.reply = REPLIES[name]('{"ok": tr', TRUNCATED[name])
    with pytest.raises(LLMError, match="incomplete"):
        generate(provider_for(name, api))


@pytest.mark.parametrize("name", PROVIDERS)
def test_rejected_key_is_reported_without_revealing_it(name, api):
    api.status = 401
    api.reply = {"error": {"message": "bad key", "type": "authentication_error", "code": 401}}
    with pytest.raises(LLMError, match="API key was rejected") as caught:
        generate(provider_for(name, api))
    assert "secret-key" not in str(caught.value)


@pytest.fixture
def clean_environment(monkeypatch):
    for name in ("LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("annual_report_qa.config.load_dotenv", lambda **_: None)
    return monkeypatch


@pytest.mark.parametrize("name", PROVIDERS)
def test_environment_alone_selects_the_provider(name, clean_environment):
    clean_environment.setenv("LLM_PROVIDER", name)
    clean_environment.setenv(f"{name.upper()}_API_KEY", "k")
    provider = create_provider(Settings.from_env())
    assert type(provider).__module__.endswith(f"{name}_provider")


def test_missing_key_names_the_variable(clean_environment):
    clean_environment.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        create_provider(Settings.from_env())


def test_unknown_provider_is_refused(clean_environment):
    clean_environment.setenv("LLM_PROVIDER", "acme")
    with pytest.raises(ConfigurationError, match="openai, gemini, anthropic"):
        Settings.from_env()


def test_settings_do_not_print_the_key():
    assert "secret" not in repr(Settings(api_key="secret"))


def test_dotenv_file_wins_over_the_machine_environment(tmp_path, clean_environment):
    """Regression: a stale key exported in the shell used to beat the one in .env."""
    clean_environment.setenv("LLM_PROVIDER", "openai")
    clean_environment.setenv("GEMINI_API_KEY", "stale")
    (tmp_path / ".env").write_text("LLM_PROVIDER=gemini\nGEMINI_API_KEY=from-file\n")
    clean_environment.setattr(
        "annual_report_qa.config.load_dotenv",
        lambda **options: load_dotenv(tmp_path / ".env", **options),
    )
    settings = Settings.from_env()
    assert (settings.provider, settings.api_key) == ("gemini", "from-file")


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_quota_error_is_named(name, api):
    api.status, api.reply = 429, {"error": {"message": "slow down", "type": "rate_limit_error"}}
    with pytest.raises(LLMError, match="rate limit or quota"):
        generate(provider_for(name, api))


@pytest.mark.parametrize("name", PROVIDERS)
def test_other_api_errors_carry_their_status(name, api):
    api.status, api.reply = 404, {"error": {"message": "no such model", "code": 404}}
    with pytest.raises(LLMError, match="404"):
        generate(provider_for(name, api))


def test_refusals_are_errors_not_answers(api):
    api.reply = openai_reply(None)
    api.reply["choices"][0]["message"]["refusal"] = "I cannot help with that"
    with pytest.raises(LLMError, match="declined"):
        generate(provider_for("openai", api))
    api.reply = anthropic_reply("", "refusal")
    with pytest.raises(LLMError, match="declined"):
        generate(provider_for("anthropic", api))
    api.reply = {"candidates": []}
    with pytest.raises(LLMError, match="declined"):
        generate(provider_for("gemini", api))
