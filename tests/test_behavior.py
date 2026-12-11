"""Behavior locks for the shared session runner and the three CLIs.

These tests use a fake client. They do not call the Anthropic API.
"""

import hashlib
import sys
from types import SimpleNamespace

import pytest

import etsy_listing_generator
import managed_agents_quickstart
import shopify_listing_generator
from managed_agents import (
    MANAGED_AGENTS,
    PRODUCTS_FILE,
    SAMPLE_FILE,
    StreamOptions,
    extract_block,
    load_products,
    run_managed_session,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_prompts_and_csv_header_are_unchanged():
    assert _sha(shopify_listing_generator.LISTINGS_PROMPT) == (
        "293804be6d50f4853a2d3fde10f8fbe399babb51f06691ba2daa8033a43fc745"
    )
    assert _sha(shopify_listing_generator.RESEARCH_PROMPT) == (
        "adebc0534986edc62f70872c4b64704f7206e908ff9e946b571992b3f31a6f08"
    )
    assert _sha(etsy_listing_generator.SYSTEM_PROMPT) == (
        "75ffebb6ec226040f61450d034da994e9a50c17dbe84b8f8f233986e7c673d4c"
    )
    header = shopify_listing_generator.SHOPIFY_CSV_COLUMNS
    assert "\n" not in header
    assert _sha(header) == (
        "5d3c25be68182952477ab7b2a18a5e14c08b20c08e98bb1e4778b2f169dabca1"
    )
    assert f"\n{header}\n" in shopify_listing_generator.LISTINGS_PROMPT


def test_default_product_paths():
    assert str(PRODUCTS_FILE) == "products.json"
    assert str(SAMPLE_FILE) == "products.sample.json"


def test_load_products_reads_existing_file(tmp_path, capsys):
    products = tmp_path / "products.json"
    sample = tmp_path / "products.sample.json"
    products.write_text('[{"name": "Real"}]')
    sample.write_text("[]")
    assert load_products(products, sample) == [{"name": "Real"}]
    assert sample.read_text() == "[]"
    assert capsys.readouterr().out == ""


def test_load_products_copies_sample_when_missing(tmp_path, capsys):
    products = tmp_path / "products.json"
    sample = tmp_path / "products.sample.json"
    sample.write_text('[{"name": "Sample"}]')
    assert load_products(products, sample) == [{"name": "Sample"}]
    assert products.read_text() == sample.read_text()
    assert capsys.readouterr().out == (
        f"No {products} found — copying {sample} as a starting point.\n"
    )


def test_extract_block_matches_the_old_csv_and_markdown_parsers():
    text = "pre\n```csv\n name,price \n```\n```markdown\n# Hi\n```\n"
    assert extract_block(text, "csv") == "name,price"
    assert extract_block(text, "markdown") == "# Hi"
    assert extract_block("no fence", "csv") is None


class _Event:
    def __init__(self, type, **kwargs):
        self.type = type
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Stream:
    def __init__(self, events):
        self._events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self._events)


class _Events:
    def __init__(self, events, log, history=None, list_error=None):
        self._events = events
        self.log = log
        self.history = history or []
        self.list_error = list_error

    def stream(self, session_id):
        self.log.append(("stream", session_id))
        return _Stream(self._events)

    def send(self, session_id, events):
        self.log.append(("send", session_id, events))

    def list(self, session_id):
        self.log.append(("list", session_id))
        if self.list_error:
            raise self.list_error
        return self.history


class _Create:
    def __init__(self, log, label, result):
        self.log = log
        self.label = label
        self.result = result
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        self.log.append((self.label, kwargs))
        return self.result


class FakeClient:
    def __init__(self, events, history=None, list_error=None):
        self.log = []
        self.agents = _Create(
            self.log, "agent", SimpleNamespace(id="agent_1", version=3)
        )
        self.environments = _Create(
            self.log, "environment", SimpleNamespace(id="env_1")
        )
        self.events_api = _Events(events, self.log, history, list_error)
        self.sessions = SimpleNamespace(
            create=self._create_session,
            events=self.events_api,
        )
        self.session_kwargs = None
        self.beta = SimpleNamespace(
            agents=self.agents,
            environments=self.environments,
            sessions=self.sessions,
        )

    def _create_session(self, **kwargs):
        self.session_kwargs = kwargs
        self.log.append(("session", kwargs))
        return SimpleNamespace(id="sess_1")


def _events():
    return [
        _Event("agent.message", content=[_Event("text", text="Hello")]),
        _Event("agent.tool_use", name="bash"),
        _Event("agent.tool_result", content="x" * 150),
        _Event("agent.custom"),
        _Event("session.status_idle"),
        _Event("agent.message", content=[_Event("text", text="HIDDEN")]),
    ]


def test_run_session_etsy_defaults_skip_extra_events(capsys):
    client = FakeClient(_events())
    text = run_managed_session(
        agent_name="Etsy Listing Generator",
        system="system",
        environment_name="etsy-listing-env",
        session_title="Etsy listing batch",
        user_prompt="list these",
        client=client,
    )
    assert text == "Hello"
    out = capsys.readouterr().out
    assert out == (
        "Agent:       agent_1\n"
        "Environment: env_1\n"
        "Session:     sess_1\n"
        "\n"
        "Hello\n"
        "[tool: bash]\n"
        "\n"
        "\n"
        "Agent finished.\n"
    )
    assert client.agents.kwargs == {
        "name": "Etsy Listing Generator",
        "model": MANAGED_AGENTS["model"],
        "system": "system",
        "tools": [{"type": MANAGED_AGENTS["toolset"]}],
    }
    assert client.environments.kwargs["config"] == {
        "type": "cloud",
        "networking": {"type": "unrestricted"},
    }
    assert client.session_kwargs == {
        "agent": "agent_1",
        "environment_id": "env_1",
        "title": "Etsy listing batch",
    }
    kinds = [entry[0] for entry in client.log]
    assert kinds.index("stream") < kinds.index("send")
    send = next(entry for entry in client.log if entry[0] == "send")
    assert send[1] == "sess_1"
    assert send[2] == [
        {
            "type": "user.message",
            "content": [{"type": "text", "text": "list these"}],
        }
    ]


def test_run_session_shopify_options_print_tool_results_and_unknown_events(capsys):
    client = FakeClient(_events())
    text = run_managed_session(
        agent_name="Shopify Listing Generator",
        system="system",
        environment_name="shopify-listing-env",
        session_title="Shopify listing batch",
        user_prompt="go",
        client=client,
        options=StreamOptions(
            tolerate_missing_attrs=True,
            show_tool_results=True,
            show_unknown_events=True,
            diagnose_empty=True,
        ),
    )
    assert text == "Hello"
    out = capsys.readouterr().out
    assert f"\n[tool_result: {'x' * 120}]\n" in out
    assert "\n[event: agent.custom]\n" in out
    assert "HIDDEN" not in out
    assert "DIAGNOSTIC" not in out


def test_run_session_quickstart_prints_version_and_discards_text(capsys):
    client = FakeClient(_events())
    text = run_managed_session(
        agent_name="Coding Assistant",
        system="You are a helpful coding assistant. Write clean, well-documented code.",
        environment_name="quickstart-env",
        session_title="Quickstart session",
        user_prompt="fib",
        client=client,
        options=StreamOptions(
            collect_text=False,
            flush_tool_use=False,
            include_agent_version=True,
        ),
    )
    assert text == ""
    out = capsys.readouterr().out
    assert out.startswith("Agent:       agent_1 (v3)\n")
    assert "[tool_result:" not in out
    assert "[event:" not in out
    assert "Hello" in out


def test_missing_attrs_match_each_scripts_old_loop():
    bare = [_Event("agent.tool_use"), _Event("session.status_idle")]
    with pytest.raises(AttributeError):
        run_managed_session(
            agent_name="n",
            system="s",
            environment_name="e",
            session_title="t",
            user_prompt="p",
            client=FakeClient(bare),
        )
    client = FakeClient(bare)
    run_managed_session(
        agent_name="n",
        system="s",
        environment_name="e",
        session_title="t",
        user_prompt="p",
        client=client,
        options=StreamOptions(tolerate_missing_attrs=True),
    )


def test_empty_shopify_stream_prints_diagnostic(capsys):
    history = [_Event("agent.message", content="saved")]
    client = FakeClient(
        [_Event("session.status_idle")],
        history=history,
    )
    text = run_managed_session(
        agent_name="n",
        system="s",
        environment_name="e",
        session_title="t",
        user_prompt="p",
        client=client,
        options=StreamOptions(diagnose_empty=True),
    )
    assert text == ""
    out = capsys.readouterr().out
    assert "\n--- DIAGNOSTIC: no agent text was streamed ---" in out
    assert "Event types seen during stream: ['session.status_idle']" in out
    assert "  agent.message: saved" in out


def test_empty_stream_diagnostic_swallows_history_errors(capsys):
    client = FakeClient([], list_error=RuntimeError("nope"))
    run_managed_session(
        agent_name="n",
        system="s",
        environment_name="e",
        session_title="t",
        user_prompt="p",
        client=client,
        options=StreamOptions(diagnose_empty=True),
    )
    assert "Could not fetch event history: nope" in capsys.readouterr().out


def test_injected_client_does_not_construct_the_sdk(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("Anthropic SDK should not be constructed")

    monkeypatch.setattr("managed_agents.Anthropic", boom)
    text = run_managed_session(
        agent_name="n",
        system="s",
        environment_name="e",
        session_title="t",
        user_prompt="p",
        client=FakeClient([_Event("session.status_idle")]),
    )
    assert text == ""


def test_shopify_help_keeps_mode_flag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["shopify_listing_generator.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        shopify_listing_generator.main()
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--mode" in help_text
    assert "listings" in help_text
    assert "research" in help_text


def test_shopify_listings_mode_still_writes_csv(monkeypatch, tmp_path, capsys):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return "```csv\nname,price\nDragon,18\n```"

    monkeypatch.setattr(shopify_listing_generator, "run_managed_session", fake_run)
    monkeypatch.setattr(
        shopify_listing_generator, "load_products", lambda: [{"name": "Dragon"}]
    )
    out = tmp_path / "out.csv"
    monkeypatch.setattr(shopify_listing_generator, "LISTINGS_OUT", out)
    monkeypatch.setattr(sys, "argv", ["shopify_listing_generator.py"])
    shopify_listing_generator.main()

    assert captured["agent_name"] == "Shopify Listing Generator"
    assert captured["environment_name"] == "shopify-listing-env"
    assert captured["session_title"] == "Shopify listing batch"
    options = captured["options"]
    assert options.tolerate_missing_attrs
    assert options.show_tool_results
    assert options.show_unknown_events
    assert options.diagnose_empty
    assert "Dragon" in captured["user_prompt"]
    assert out.read_text(encoding="utf-8") == "name,price\nDragon,18"
    assert "1 variant rows" in capsys.readouterr().out


def test_shopify_empty_stream_does_not_write_csv(monkeypatch, tmp_path):
    out = tmp_path / "out.csv"
    monkeypatch.setattr(shopify_listing_generator, "LISTINGS_OUT", out)
    monkeypatch.setattr(
        shopify_listing_generator, "run_managed_session", lambda **kwargs: "  \n"
    )
    monkeypatch.setattr(shopify_listing_generator, "load_products", lambda: [])
    monkeypatch.setattr(sys, "argv", ["shopify_listing_generator.py"])
    shopify_listing_generator.main()
    assert not out.exists()


def test_shopify_research_mode_saves_markdown_or_raw(monkeypatch, tmp_path, capsys):
    research = tmp_path / "market_research.md"
    monkeypatch.setattr(shopify_listing_generator, "RESEARCH_OUT", research)
    monkeypatch.setattr(shopify_listing_generator, "load_products", lambda: [])
    monkeypatch.setattr(
        sys, "argv", ["shopify_listing_generator.py", "--mode", "research"]
    )
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return "```markdown\n# Report\n```"

    monkeypatch.setattr(shopify_listing_generator, "run_managed_session", fake_run)
    shopify_listing_generator.main()
    assert captured["agent_name"] == "Shopify Market Researcher"
    assert captured["environment_name"] == "shopify-research-env"
    assert research.read_text(encoding="utf-8") == "# Report"

    monkeypatch.setattr(
        shopify_listing_generator,
        "run_managed_session",
        lambda **kwargs: "plain research",
    )
    shopify_listing_generator.main()
    assert research.read_text(encoding="utf-8") == "plain research"
    assert "saved raw output" in capsys.readouterr().out


def test_etsy_cli_still_writes_csv(monkeypatch, tmp_path, capsys):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return "```csv\nname,title\nDragon,A title\n```"

    monkeypatch.setattr(etsy_listing_generator, "run_managed_session", fake_run)
    monkeypatch.setattr(
        etsy_listing_generator, "load_products", lambda: [{"name": "Dragon"}]
    )
    out = tmp_path / "listings.csv"
    monkeypatch.setattr(etsy_listing_generator, "OUTPUT_FILE", out)
    etsy_listing_generator.main()
    assert captured["agent_name"] == "Etsy Listing Generator"
    assert captured["environment_name"] == "etsy-listing-env"
    assert captured["session_title"] == "Etsy listing batch"
    assert "options" not in captured
    assert out.read_text(encoding="utf-8") == "name,title\nDragon,A title"
    assert "1 listings" in capsys.readouterr().out

    monkeypatch.setattr(
        etsy_listing_generator, "run_managed_session", lambda **kwargs: "no csv"
    )
    etsy_listing_generator.main()
    assert "No ```csv block found" in capsys.readouterr().out


def test_quickstart_keeps_prompt_and_version_option(monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return ""

    monkeypatch.setattr(managed_agents_quickstart, "run_managed_session", fake_run)
    managed_agents_quickstart.main()
    assert captured["agent_name"] == "Coding Assistant"
    assert captured["environment_name"] == "quickstart-env"
    assert captured["session_title"] == "Quickstart session"
    assert captured["system"] == (
        "You are a helpful coding assistant. Write clean, well-documented code."
    )
    assert captured["user_prompt"] == (
        "Create a Python script that generates the first 20 Fibonacci "
        "numbers and saves them to fibonacci.txt, then verify the file."
    )
    options = captured["options"]
    assert options.collect_text is False
    assert options.flush_tool_use is False
    assert options.include_agent_version is True
    assert options.show_tool_results is False
    assert options.diagnose_empty is False
