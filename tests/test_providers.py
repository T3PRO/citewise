import json
from typing import Any

import anthropic
import httpx
import httpx2
import pytest

from citewise.chunking import Passage
from citewise.providers import (
    ClaudeProvider,
    ExtractiveProvider,
    OllamaProvider,
    ProviderError,
    make_provider,
)

PASSAGES = [Passage("a.md", "Doors", "The north door opens at 08:00.", "lines 1-1")]
DRAFT = {
    "claims": [
        {
            "source": 1,
            "quote": "The north door opens at 08:00.",
            "text": "The north door opens at 08:00.",
        }
    ],
    "answerable": True,
}


def ollama(reply: httpx.Response, seen: list[dict[str, Any]] | None = None) -> OllamaProvider:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return reply

    return OllamaProvider("test", transport=httpx.MockTransport(handle))


def test_ollama_sends_a_schema_and_parses_the_reply() -> None:
    seen: list[dict[str, Any]] = []
    reply = httpx.Response(200, json={"message": {"content": json.dumps(DRAFT)}})
    draft = ollama(reply, seen).draft("When does the north door open?", PASSAGES)
    assert draft.claims[0].source == 1
    assert list(seen[0]["format"]["properties"]) == ["claims", "answerable"]
    assert "The north door opens" in seen[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(404, json={"error": "model not found"}),
        httpx.Response(200, json={"message": {"content": '{"claims": ['}}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="not json"),
    ],
)
def test_bad_ollama_replies_become_provider_errors(reply: httpx.Response) -> None:
    with pytest.raises(ProviderError):
        ollama(reply).draft("question", PASSAGES)


def claude(status: int, body: dict[str, Any], seen: list[dict[str, Any]]) -> ClaudeProvider:
    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(status, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    return ClaudeProvider(
        client=anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
    )


def message(stop_reason: str, text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def test_claude_uses_structured_outputs() -> None:
    seen: list[dict[str, Any]] = []
    provider = claude(200, message("end_turn", json.dumps(DRAFT)), seen)
    assert provider.draft("When?", PASSAGES).answerable
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"
    assert seen[0]["output_config"]["effort"] == "low"
    assert "temperature" not in seen[0]


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_claude_reply_that_stopped_early_is_not_used(reason: str) -> None:
    with pytest.raises(ProviderError, match=reason):
        claude(200, message(reason, json.dumps(DRAFT)), []).draft("When?", PASSAGES)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_claude_api_errors_become_provider_errors(status: int) -> None:
    body = {"type": "error", "error": {"type": "x", "message": "no"}}
    with pytest.raises(ProviderError):
        claude(status, body, []).draft("When?", PASSAGES)


def test_extractive_refuses_without_overlap() -> None:
    assert not ExtractiveProvider().draft("What is the parking fee?", PASSAGES).answerable


def test_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        make_provider("nope")
