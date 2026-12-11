"""
Claude Managed Agents — runnable quickstart.

Prereqs:
    pip install anthropic
    export ANTHROPIC_API_KEY=...

Run:
    python managed_agents_quickstart.py

This script:
  1. Creates an Agent (model + system prompt + pre-built toolset).
  2. Creates an Environment (cloud container w/ unrestricted networking).
  3. Starts a Session bound to that Agent + Environment.
  4. Opens the SSE event stream, sends a user message, and prints
     agent output / tool calls until the session goes idle.

All Managed Agents endpoints are beta. The model, beta header, and toolset
live in managed_agents.MANAGED_AGENTS. The SDK sends that beta header
automatically.
"""

from managed_agents import StreamOptions, run_managed_session


def main() -> None:
    # Create an agent, an environment, and a session, then stream events until
    # idle. The stream opens before the user message is sent.
    user_prompt = (
        "Create a Python script that generates the first 20 Fibonacci "
        "numbers and saves them to fibonacci.txt, then verify the file."
    )
    run_managed_session(
        agent_name="Coding Assistant",
        system=(
            "You are a helpful coding assistant. "
            "Write clean, well-documented code."
        ),
        environment_name="quickstart-env",
        session_title="Quickstart session",
        user_prompt=user_prompt,
        options=StreamOptions(
            collect_text=False,
            flush_tool_use=False,
            include_agent_version=True,
        ),
    )


if __name__ == "__main__":
    main()
