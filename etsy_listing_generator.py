"""
Etsy Listing Generator — Claude Managed Agent.

Reads products.json, sends them to a Managed Agent that:
  - researches competitor titles via web search
  - drafts Etsy-optimized title, description, tags, materials
  - writes a ready-to-import CSV inside the cloud container
  - prints the CSV back so we can save it locally

Usage:
    cp products.sample.json products.json   # edit with your real products
    set ANTHROPIC_API_KEY=sk-ant-...
    py etsy_listing_generator.py

Output: listings.csv in the current directory.
"""

import json
from pathlib import Path

from managed_agents import PRODUCTS_FILE, extract_block, load_products, run_managed_session

OUTPUT_FILE = Path("listings.csv")

SYSTEM_PROMPT = """You are an Etsy listing specialist for a 3D printing shop.
You write listings that rank well in Etsy search and convert browsers into buyers.

ETSY SEO RULES (follow exactly):
- Title: max 140 characters. Front-load the most searched keyword phrase.
  Use natural language, not keyword stuffing. Include the product type early.
- Tags: exactly 13 tags. Each tag max 20 characters. Use multi-word phrases
  (e.g. "desk organizer" not "desk"). No duplicates, no single words when a
  phrase fits. Mix broad + niche + gift-occasion tags.
- Materials: list filament type and any finishing (e.g. "PLA plastic", "PETG").
- Description: first 160 characters are critical for SEO — pack the main
  keywords there naturally. Then bullet points covering: what it is, who it's
  for, dimensions, colors, print details, shipping/handling, gift use cases.

WORKFLOW:
1. For each product, do a quick web_search for "<product type> etsy" to see
   what top sellers' titles look like. Use that to inform your keyword choices.
2. Write the listing fields.
3. After all products are done, write a CSV file at /tmp/listings.csv with
   these exact columns:
   name,title,description,tags,materials,price_usd
   - Quote fields with commas/newlines using standard CSV escaping (double quotes).
   - Tags column: pipe-separated (e.g. "dragon toy|fidget gift|3d printed")
4. Use the bash tool to `cat /tmp/listings.csv` so the full CSV appears in
   your final message — wrapped in a fenced ```csv block so it's easy to parse.

Be efficient. Don't ask clarifying questions — make reasonable choices."""


def main() -> None:
    products = load_products()
    print(f"Loaded {len(products)} products from {PRODUCTS_FILE}\n")

    user_prompt = (
        "Generate Etsy listings for the following products. "
        "Research competitor titles for each one before writing.\n\n"
        f"```json\n{json.dumps(products, indent=2)}\n```"
    )

    # Full toolset gives the agent bash, file ops, and web search.
    output_text = run_managed_session(
        agent_name="Etsy Listing Generator",
        system=SYSTEM_PROMPT,
        environment_name="etsy-listing-env",
        session_title="Etsy listing batch",
        user_prompt=user_prompt,
    )

    csv_body = extract_block(output_text, "csv")
    if csv_body:
        OUTPUT_FILE.write_text(csv_body, encoding="utf-8")
        print(f"\nSaved {OUTPUT_FILE} ({len(csv_body.splitlines()) - 1} listings).")
        print("Import into Etsy via Shop Manager → Listings → Import CSV.")
    else:
        print(
            "\nNo ```csv block found in the agent output. "
            "Re-run, or check the streamed output above."
        )


if __name__ == "__main__":
    main()
