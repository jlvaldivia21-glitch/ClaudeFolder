"""Shared Managed Agents setup for the listing scripts and the quickstart.

The three scripts used to each create an agent, an environment, and a session,
then stream events until idle. That skeleton lives here. Per-script differences
(which events get printed, whether an empty stream dumps session history) stay
in StreamOptions so the CLI output does not change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic import Anthropic

# Model name and Managed Agents beta header, in one place.
# The SDK sets anthropic-beta to beta_header on these routes. Passing the same
# value through betas= duplicates it, so this module does not send the header.
MANAGED_AGENTS = {
    "model": "claude-sonnet-4-6",
    "beta_header": "managed-agents-2026-04-01",
    "toolset": "agent_toolset_20260401",
}

PRODUCTS_FILE = Path("products.json")
SAMPLE_FILE = Path("products.sample.json")


@dataclass(frozen=True)
class StreamOptions:
    """Differences between the three copied streaming loops.

    Defaults match the Etsy script. Shopify turns on tool results, unknown
    events, missing-attribute fallbacks, and the empty-stream diagnostic.
    The quickstart prints the agent version, skips flushing tool lines, and
    does not keep the streamed text.
    """

    collect_text: bool = True
    flush_tool_use: bool = True
    tolerate_missing_attrs: bool = False
    show_tool_results: bool = False
    show_unknown_events: bool = False
    include_agent_version: bool = False
    diagnose_empty: bool = False


def load_products(
    products_file: Path = PRODUCTS_FILE,
    sample_file: Path = SAMPLE_FILE,
) -> list[dict[str, Any]]:
    if not products_file.exists():
        print(
            f"No {products_file} found — copying {sample_file} as a starting point."
        )
        products_file.write_text(sample_file.read_text())
    return json.loads(products_file.read_text())


def extract_block(text: str, lang: str) -> str | None:
    match = re.search(rf"```{lang}\s*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


def run_managed_session(
    *,
    agent_name: str,
    system: str,
    environment_name: str,
    session_title: str,
    user_prompt: str,
    client: Any | None = None,
    options: StreamOptions | None = None,
) -> str:
    options = options or StreamOptions()
    if client is None:
        client = Anthropic()

    # beta_header is part of MANAGED_AGENTS so it cannot drift from the model.
    # It is intentionally not sent: the SDK already attaches it.
    if not MANAGED_AGENTS["beta_header"]:
        raise RuntimeError("MANAGED_AGENTS beta_header is empty")

    agent = client.beta.agents.create(
        name=agent_name,
        model=MANAGED_AGENTS["model"],
        system=system,
        tools=[{"type": MANAGED_AGENTS["toolset"]}],  # bash, files, web, etc.
    )
    if options.include_agent_version:
        print(f"Agent:       {agent.id} (v{agent.version})")
    else:
        print(f"Agent:       {agent.id}")

    environment = client.beta.environments.create(
        name=environment_name,
        config={"type": "cloud", "networking": {"type": "unrestricted"}},
    )
    print(f"Environment: {environment.id}")

    session = client.beta.sessions.create(
        agent=agent.id,
        environment_id=environment.id,
        title=session_title,
    )
    print(f"Session:     {session.id}\n")

    full_text: list[str] = []
    event_log: list[str] = []

    # Open the stream first, then send. The API buffers events until a stream
    # attaches.
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[
                {
                    "type": "user.message",
                    "content": [{"type": "text", "text": user_prompt}],
                }
            ],
        )

        for event in stream:
            event_log.append(event.type)
            match event.type:
                case "agent.message":
                    content = _message_content(event, options)
                    for block in content:
                        if getattr(block, "type", None) == "text":
                            print(block.text, end="", flush=True)
                            if options.collect_text:
                                full_text.append(block.text)
                case "agent.tool_use":
                    name = _tool_name(event, options)
                    print(f"\n[tool: {name}]", flush=options.flush_tool_use)
                case "agent.tool_result" if options.show_tool_results:
                    preview = str(getattr(event, "content", ""))[:120]
                    print(f"\n[tool_result: {preview}]", flush=True)
                case "session.status_idle":
                    print("\n\nAgent finished.")
                    break
                case _ if options.show_unknown_events:
                    # Unknown event type — show it so we can debug.
                    print(f"\n[event: {event.type}]", flush=True)

    output_text = "".join(full_text)
    if options.diagnose_empty and not output_text.strip():
        _print_empty_stream_diagnostic(client, session.id, event_log)
    return output_text


def _message_content(event: Any, options: StreamOptions) -> Any:
    if options.tolerate_missing_attrs:
        return getattr(event, "content", []) or []
    return event.content


def _tool_name(event: Any, options: StreamOptions) -> str:
    if options.tolerate_missing_attrs:
        return getattr(event, "name", "?")
    return event.name


def _print_empty_stream_diagnostic(
    client: Any, session_id: str, event_log: list[str]
) -> None:
    # Nothing streamed: dump diagnostics and fetch full history from the API.
    print("\n--- DIAGNOSTIC: no agent text was streamed ---")
    print(f"Event types seen during stream: {event_log}")
    try:
        history = client.beta.sessions.events.list(session_id)
        print("\n--- Full session event history (from API) ---")
        for ev in history:
            etype = getattr(ev, "type", "?")
            payload = str(getattr(ev, "content", ev))[:300]
            print(f"  {etype}: {payload}")
    except Exception as exc:
        print(f"Could not fetch event history: {exc}")
