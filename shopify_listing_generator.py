"""
Shopify Listing Generator + Market Research — Claude Managed Agent.

Two modes:
  listings   Generate Shopify-ready product CSV (default)
  research   Generate a competitor / keyword research report (no CSV)

Usage:
    cp products.sample.json products.json   # edit with your real products
    set ANTHROPIC_API_KEY=sk-ant-...

    py shopify_listing_generator.py                    # listings mode
    py shopify_listing_generator.py --mode research    # research only

Outputs:
    listings mode  -> shopify_products.csv  (import via Shopify Admin → Products → Import)
    research mode  -> market_research.md
"""

import argparse
import json
import re
from pathlib import Path

from anthropic import Anthropic

PRODUCTS_FILE = Path("products.json")
SAMPLE_FILE = Path("products.sample.json")
LISTINGS_OUT = Path("shopify_products.csv")
RESEARCH_OUT = Path("market_research.md")


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

LISTINGS_PROMPT = """You are a Shopify listing specialist for a 3D printing shop.
You write product pages that rank in Google + Shopify search and convert.

SHOPIFY SEO RULES:
- Title: 50-65 characters, front-loaded with the strongest keyword phrase.
- SEO Title (meta): max 60 characters, can differ from product title.
- SEO Description (meta): max 160 characters, packed with primary keywords
  written as natural copy.
- Body (HTML): rich product description using <p>, <ul>/<li>, <strong>.
  Open with a 1-2 sentence hook that contains the main keyword. Then bullet
  list: key features, dimensions, materials, color options, print details,
  shipping/handling, gift use cases.
- Tags: comma-separated keywords (no length limit per tag like Etsy).
  Aim for 10-15 tags mixing broad search terms, niche terms, and gift occasions.
- Handle: lowercase, hyphenated URL slug derived from the title.

WORKFLOW:
1. For each product, web_search "<product type> shopify" or
   "<product type> buy online" to see how top competitors describe and
   position similar items. Note their keyword choices.
2. Write the listing fields, one variant per color.
3. Build the CSV at /tmp/shopify_products.csv with EXACTLY these columns
   (Shopify's official import format — order matters):

Handle,Title,Body (HTML),Vendor,Product Category,Type,Tags,Published,Option1 Name,Option1 Value,Variant SKU,Variant Grams,Variant Inventory Tracker,Variant Inventory Qty,Variant Inventory Policy,Variant Fulfillment Service,Variant Price,Variant Requires Shipping,Variant Taxable,SEO Title,SEO Description,Status

VARIANT ROWS:
- The FIRST row for a product fills in ALL columns.
- Each ADDITIONAL color is a NEW row that shares the same Handle but leaves
  Title, Body (HTML), Vendor, Product Category, Type, Tags, Published,
  SEO Title, SEO Description, Status BLANK. Only fill Option1 Value, Variant
  SKU, Variant Grams, Variant Inventory Tracker (=shopify), Variant Inventory
  Qty, Variant Inventory Policy (=deny), Variant Fulfillment Service (=manual),
  Variant Price (= target_price_usd), Variant Requires Shipping (=TRUE),
  Variant Taxable (=TRUE).
- Option1 Name = "Color"
- Published = TRUE, Status = active
- Variant SKU = "<sku_prefix>-<COLOR-SHORT>"  (e.g. DRAGON-FIDGET-BLK)
- Variant Grams = weight_grams from the product
- Use proper CSV escaping: wrap fields with commas/quotes/newlines in double
  quotes; escape internal double quotes by doubling them.

4. After writing the CSV, run `cat /tmp/shopify_products.csv` so the full
   content appears in your final message wrapped in a fenced ```csv block.

Be efficient. Make reasonable defaults, don't ask questions."""


RESEARCH_PROMPT = """You are a market research analyst for a 3D printing shop
selling on Shopify. You produce sharp, actionable competitor + keyword research.

For each product the user provides, do the following:

1. Run 2-3 targeted web searches:
   - "<product type> for sale" / "buy <product type>"
   - "best <product type> <year>" or "<product type> reddit"
   - one niche/long-tail variant
2. From the search results, extract:
   - Top 5 competitor product titles (verbatim) with their source
   - Recurring keywords and phrases across listings
   - Observed price range (low / median / high)
   - Common selling points and differentiators
   - Gaps or weak spots in competitor listings (things missing, things buyers
     complain about in reviews if visible)
3. For each product write a section with these subheadings:
   ## <Product name>
   ### Top competitor titles
   ### Common keywords
   ### Price landscape
   ### Positioning angles for us
   ### Suggested SEO title (1 line)
   ### Suggested 10-tag set (comma separated)

4. Finish with a top-level `## Cross-cutting opportunities` section
   summarizing patterns you see across all products (e.g. "every competitor
   misses gift-ready packaging — we should lead with that").

5. Save the full report to /tmp/market_research.md, then run
   `cat /tmp/market_research.md` so the complete report appears in your final
   message wrapped in a fenced ```markdown block.

Be concrete. Quote competitor titles verbatim. No fluff."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_products() -> list[dict]:
    if not PRODUCTS_FILE.exists():
        print(f"No {PRODUCTS_FILE} found — copying {SAMPLE_FILE} as a starting point.")
        PRODUCTS_FILE.write_text(SAMPLE_FILE.read_text())
    return json.loads(PRODUCTS_FILE.read_text())


def extract_block(text: str, lang: str) -> str | None:
    match = re.search(rf"```{lang}\s*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["listings", "research"],
        default="listings",
        help="listings = generate Shopify CSV; research = competitor + keyword report",
    )
    args = parser.parse_args()

    products = load_products()
    print(f"Loaded {len(products)} products from {PRODUCTS_FILE}")
    print(f"Mode: {args.mode}\n")

    if args.mode == "listings":
        system_prompt = LISTINGS_PROMPT
        agent_name = "Shopify Listing Generator"
        env_name = "shopify-listing-env"
        session_title = "Shopify listing batch"
        user_prompt = (
            "Generate Shopify product listings for the following products. "
            "Research competitors first, then build the CSV.\n\n"
            f"```json\n{json.dumps(products, indent=2)}\n```"
        )
    else:
        system_prompt = RESEARCH_PROMPT
        agent_name = "Shopify Market Researcher"
        env_name = "shopify-research-env"
        session_title = "Market research batch"
        user_prompt = (
            "Run market research for the following products. Produce the full "
            "report described in your instructions.\n\n"
            f"```json\n{json.dumps(products, indent=2)}\n```"
        )

    client = Anthropic()

    agent = client.beta.agents.create(
        name=agent_name,
        model="claude-sonnet-4-6",
        system=system_prompt,
        tools=[{"type": "agent_toolset_20260401"}],
    )
    print(f"Agent:       {agent.id}")

    environment = client.beta.environments.create(
        name=env_name,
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
                    for block in getattr(event, "content", []) or []:
                        if getattr(block, "type", None) == "text":
                            print(block.text, end="", flush=True)
                            full_text.append(block.text)
                case "agent.tool_use":
                    print(f"\n[tool: {getattr(event, 'name', '?')}]", flush=True)
                case "agent.tool_result":
                    preview = str(getattr(event, "content", ""))[:120]
                    print(f"\n[tool_result: {preview}]", flush=True)
                case "session.status_idle":
                    print("\n\nAgent finished.")
                    break
                case _:
                    # Unknown event type — show it so we can debug
                    print(f"\n[event: {event.type}]", flush=True)

    output_text = "".join(full_text)

    # If nothing streamed, dump diagnostics + fetch full history from the API
    if not output_text.strip():
        print("\n--- DIAGNOSTIC: no agent text was streamed ---")
        print(f"Event types seen during stream: {event_log}")
        try:
            history = client.beta.sessions.events.list(session.id)
            print("\n--- Full session event history (from API) ---")
            for ev in history:
                etype = getattr(ev, "type", "?")
                payload = str(getattr(ev, "content", ev))[:300]
                print(f"  {etype}: {payload}")
        except Exception as exc:
            print(f"Could not fetch event history: {exc}")
        return

    if args.mode == "listings":
        body = extract_block(output_text, "csv")
        if body:
            LISTINGS_OUT.write_text(body, encoding="utf-8")
            rows = len(body.splitlines()) - 1
            print(f"\nSaved {LISTINGS_OUT} ({rows} variant rows).")
            print("Import via Shopify Admin → Products → Import → upload this CSV.")
        else:
            print(f"\nNo ```csv block found. Check the streamed output above.")
    else:
        body = extract_block(output_text, "markdown") or extract_block(output_text, "md")
        if body:
            RESEARCH_OUT.write_text(body, encoding="utf-8")
            print(f"\nSaved {RESEARCH_OUT}.")
        else:
            # Fallback: save the raw streamed output so research isn't lost.
            RESEARCH_OUT.write_text(output_text, encoding="utf-8")
            print(
                f"\nNo ```markdown block found — saved raw output to {RESEARCH_OUT}."
            )


if __name__ == "__main__":
    main()
