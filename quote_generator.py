"""
3D Print Farm — Quote & Feasibility Agent.

Two modes:
  quote       Client sends an STL description / specs → agent drafts a quote
  feasibility Internal: "can we do 200 of X?" → agent runs the numbers

The agent uses your print_farm_config.json (printers, filaments, pricing,
production capacity) to generate accurate estimates.

Usage:
    Fill in print_farm_config.json with your real numbers first!

    set ANTHROPIC_API_KEY=sk-ant-...

    # Client quote — paste their message or describe the job
    py quote_generator.py --mode quote "Can you print 10 of these phone stands in PETG black? Each is about 80x60x40mm, ~25g. Need them by next Wednesday."

    # Internal feasibility — short production run analysis
    py quote_generator.py --mode feasibility "Is it feasible to do a run of 200 cable organizers? Each piece is ~45g PLA, 90 min print, 70x50x30mm. Client wants them in 3 weeks."

    # Interactive mode — keep sending requests in a loop
    py quote_generator.py --interactive

Outputs:
    quote mode       -> prints formatted quote + saves to quotes/<timestamp>.md
    feasibility mode -> prints analysis + saves to feasibility/<timestamp>.md
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import io
import os
from dotenv import load_dotenv
load_dotenv(override=True)  # reads .env file; override=True so .env wins over empty system vars

# Fix Windows console encoding — agent output may contain unicode/emoji
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from anthropic import Anthropic

CONFIG_FILE = Path("print_farm_config.json")
QUOTES_DIR = Path("quotes")
FEASIBILITY_DIR = Path("feasibility")

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

QUOTE_PROMPT_TEMPLATE = """You are the quoting engine for a 3D printing farm.
You generate professional, accurate quotes for clients who send you print jobs.

HERE IS THE FARM'S CONFIGURATION (printers, filament stock, pricing rules):
```json
{config}
```

QUOTING WORKFLOW:
1. Parse the client's request. Extract: part description, quantity, material,
   color, dimensions (if given), estimated weight per piece (if given),
   estimated print time per piece (if given), deadline.
2. If dimensions are given but weight/time aren't, estimate them:
   - Weight: rough volume (bounding box × 15-25% infill density) × filament
     density (PLA=1.24 g/cm³, PETG=1.27, ABS=1.04, TPU=1.21).
   - Print time: weight ÷ ~40g/hr for standard, ~80g/hr for fast printers.
     Adjust for complexity described.
3. Pick the best printer(s) from the config — part must fit the build volume,
   printer must support the filament, prefer available printers.
4. Calculate costs using the pricing config:
   - Material cost = (weight_g / 1000) × cost_per_kg
   - Electricity = print_hours × (wattage/1000) × cost_per_kwh
   - Machine time = print_hours × depreciation_per_hour
   - Labor = (setup_minutes + post_processing_minutes × qty) / 60 × labor_rate
   - Subtotal = (material + electricity + machine) × qty + labor
   - Apply margin, rush fee if deadline < rush_threshold_days, bulk discount
5. Check filament stock: flag if spools_on_hand can't cover the job weight.
6. Draft a professional quote with:
   - Job summary (what, how many, what material/color)
   - Printer assignment
   - Per-unit cost breakdown
   - Total price
   - Estimated timeline (print days = total_print_hours ÷ max_daily_hours,
     accounting for parallel printers and failure rate)
   - Stock warnings if applicable
   - A polite, ready-to-send client message version at the end

7. Output the quote in a ```markdown block so it can be saved.

Be precise with numbers. Show your math briefly. If info is missing, state
your assumptions clearly. Never lowball — include the failure rate buffer."""


FEASIBILITY_PROMPT_TEMPLATE = """You are the production planning engine for a 3D printing farm.
You analyze whether a short production run (typically 50-500 pieces) is feasible
and profitable given the farm's current capacity and inventory.

HERE IS THE FARM'S CONFIGURATION:
```json
{config}
```

FEASIBILITY ANALYSIS WORKFLOW:
1. Parse the request. Extract: part description, quantity, material, color(s),
   weight per piece, print time per piece, dimensions, deadline if any.
2. Estimate weight/time if not given (same method as quoting).
3. Calculate total production metrics:
   - Total print hours = time_per_piece × quantity × (1 + failure_rate/100)
   - Parts per printer per day = max_daily_hours / (time_per_piece + swap_time)
   - Total production days = quantity × (1 + failure_rate) / (parts_per_day × parallel_printers)
   - Total filament needed (kg) = weight_per_piece × quantity × (1 + failure_rate) / 1000
   - Filament spools needed vs on hand
4. Cost analysis at production run scale:
   - Material, electricity, machine depreciation, labor (setup + post-processing + QC)
   - Apply bulk discount tier from config
   - Calculate per-unit cost, break-even price, suggested retail with margin
5. Bottleneck analysis:
   - Printer capacity: can your fleet handle this in the timeframe?
   - Filament stock: do you need to order more? How many spools?
   - Labor: total post-processing hours, is this a one-person job?
   - Build plate utilization: can you nest multiple parts per plate?
6. Risk flags:
   - Tight deadline vs capacity
   - Single-printer dependency
   - Filament stock shortfall
   - High failure rate items (overhangs, bridging, thin walls)
7. Recommendation: GO / CONDITIONAL / NO-GO with clear reasoning.
8. If GO/CONDITIONAL, include:
   - Suggested timeline with milestones
   - Filament order list if needed
   - Printer schedule (which printers, how many days each)
   - Recommended retail price range for profitability

Output in a ```markdown block.

Be honest about what's tight. Don't sugarcoat capacity constraints.
If the run is marginal, say so and explain what would make it viable
(e.g. "feasible if you add one more printer" or "only works with 2-week lead time")."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config() -> dict:
    if not CONFIG_FILE.exists():
        print(f"ERROR: {CONFIG_FILE} not found. Fill it in with your farm details first.")
        sys.exit(1)
    config = json.loads(CONFIG_FILE.read_text())
    # Basic sanity check — warn if it looks unfilled
    printers = config.get("printers", [])
    if printers and printers[0].get("name", "").startswith("PRINTER NAME"):
        print("WARNING: print_farm_config.json still has placeholder values.")
        print("Fill it in with your real printers, filaments, and pricing first.\n")
    return config


def extract_markdown(text: str) -> str | None:
    import re
    match = re.search(r"```markdown\s*\n(.*?)```", text, re.DOTALL)
    if not match:
        match = re.search(r"```md\s*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


def save_output(text: str, mode: str) -> Path:
    out_dir = QUOTES_DIR if mode == "quote" else FEASIBILITY_DIR
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"{timestamp}.md"

    body = extract_markdown(text)
    if body:
        out_file.write_text(body, encoding="utf-8")
    else:
        out_file.write_text(text, encoding="utf-8")
    return out_file


def run_agent(client: Anthropic, config: dict, mode: str, user_message: str) -> str:
    if mode == "quote":
        system = QUOTE_PROMPT_TEMPLATE.format(config=json.dumps(config, indent=2))
        agent_name = "Print Farm Quoting Agent"
    else:
        system = FEASIBILITY_PROMPT_TEMPLATE.format(config=json.dumps(config, indent=2))
        agent_name = "Print Farm Feasibility Analyzer"

    agent = client.beta.agents.create(
        name=agent_name,
        model="claude-sonnet-4-6",
        system=system,
        tools=[{"type": "agent_toolset_20260401"}],
    )
    print(f"Agent:       {agent.id}")

    environment = client.beta.environments.create(
        name="print-farm-env",
        config={"type": "cloud", "networking": {"type": "unrestricted"}},
    )
    print(f"Environment: {environment.id}")

    session = client.beta.sessions.create(
        agent=agent.id,
        environment_id=environment.id,
        title=f"{mode} — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    )
    print(f"Session:     {session.id}\n")

    full_text: list[str] = []

    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[
                {
                    "type": "user.message",
                    "content": [{"type": "text", "text": user_message}],
                }
            ],
        )

        for event in stream:
            match event.type:
                case "agent.message":
                    for block in getattr(event, "content", []) or []:
                        if getattr(block, "type", None) == "text":
                            print(block.text, end="", flush=True)
                            full_text.append(block.text)
                case "agent.tool_use":
                    print(f"\n[tool: {getattr(event, 'name', '?')}]", flush=True)
                case "session.status_idle":
                    print("\n\nAgent finished.")
                    break

    return "".join(full_text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D Print Farm — Quote & Feasibility Agent"
    )
    parser.add_argument(
        "--mode",
        choices=["quote", "feasibility"],
        default="quote",
        help="quote = client job quote; feasibility = production run analysis",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive loop — keep sending requests",
    )
    parser.add_argument(
        "message",
        nargs="*",
        help="The client request or feasibility question (or use --interactive)",
    )
    args = parser.parse_args()

    config = load_config()
    client = Anthropic()

    if args.interactive:
        print("=== 3D Print Farm Agent — Interactive Mode ===")
        print("Type 'quote: <message>' or 'feasibility: <message>'")
        print("Type 'quit' to exit.\n")

        while True:
            try:
                raw = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if raw.lower() in ("quit", "exit", "q"):
                break
            if not raw:
                continue

            if raw.lower().startswith("feasibility:"):
                mode = "feasibility"
                message = raw[len("feasibility:"):].strip()
            elif raw.lower().startswith("quote:"):
                mode = "quote"
                message = raw[len("quote:"):].strip()
            else:
                mode = "quote"
                message = raw

            output = run_agent(client, config, mode, message)
            out_file = save_output(output, mode)
            print(f"\nSaved to {out_file}")

    else:
        message = " ".join(args.message)
        if not message:
            print("Provide a message or use --interactive. Example:")
            print('  py quote_generator.py "Print 10 phone stands in black PETG, 80x60x40mm"')
            print('  py quote_generator.py --mode feasibility "200 cable clips, 15g PLA each"')
            sys.exit(1)

        output = run_agent(client, config, args.mode, message)
        out_file = save_output(output, args.mode)
        print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
