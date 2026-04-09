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

All Managed Agents endpoints are beta; the SDK sets the
`managed-agents-2026-04-01` beta header automatically.
"""

from anthropic import Anthropic


def main() -> None:
    client = Anthropic()

    # 1. Agent — create once, reuse agent.id across sessions.
    agent = client.beta.agents.create(
        name="Coding Assistant",
        model="claude-sonnet-4-6",
        system=(
            "You are a helpful coding assistant. "
            "Write clean, well-documented code."
        ),
        tools=[{"type": "agent_toolset_20260401"}],  # bash, files, web, etc.
    )
    print(f"Agent:       {agent.id} (v{agent.version})")

    # 2. Environment — container template.
    environment = client.beta.environments.create(
        name="quickstart-env",
        config={
            "type": "cloud",
            "networking": {"type": "unrestricted"},
        },
    )
    print(f"Environment: {environment.id}")

    # 3. Session — a running agent instance.
    session = client.beta.sessions.create(
        agent=agent.id,
        environment_id=environment.id,
        title="Quickstart session",
    )
    print(f"Session:     {session.id}\n")

    # 4. Stream events. Open the stream first, then send the user message —
    #    the API buffers events until a stream attaches.
    user_prompt = (
        "Create a Python script that generates the first 20 Fibonacci "
        "numbers and saves them to fibonacci.txt, then verify the file."
    )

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
            match event.type:
                case "agent.message":
                    for block in event.content:
                        if getattr(block, "type", None) == "text":
                            print(block.text, end="", flush=True)
                case "agent.tool_use":
                    print(f"\n[tool: {event.name}]")
                case "session.status_idle":
                    print("\n\nAgent finished.")
                    break


if __name__ == "__main__":
    main()
