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
from pathlib import Path

from managed_agents import (
    PRODUCTS_FILE,
    StreamOptions,
    extract_block,
    load_products,
    run_managed_session,
)

LISTINGS_OUT = Path("shopify_products.csv")
RESEARCH_OUT = Path("market_research.md")

# Source lines stay under the ruff limit. Joined, this is still the one Shopify
# CSV header the prompt tells the agent to use.
SHOPIFY_CSV_COLUMNS = (
    "Handle,Title,Body (HTML),Vendor,Product Category,Type,Tags,Published,"
    "Option1 Name,Option1 Value,Variant SKU,Variant Grams,"
    "Variant Inventory Tracker,Variant Inventory Qty,"
    "Variant Inventory Policy,Variant Fulfillment Service,Variant Price,"
    "Variant Requires Shipping,Variant Taxable,SEO Title,SEO Description,"
    "Status"
)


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

@@SHOPIFY_CSV_COLUMNS@@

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

Be efficient. Make reasonable defaults, don't ask questions.""".replace(
    "@@SHOPIFY_CSV_COLUMNS@@", SHOPIFY_CSV_COLUMNS
)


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

    output_text = run_managed_session(
        agent_name=agent_name,
        system=system_prompt,
        environment_name=env_name,
        session_title=session_title,
        user_prompt=user_prompt,
        options=StreamOptions(
            tolerate_missing_attrs=True,
            show_tool_results=True,
            show_unknown_events=True,
            diagnose_empty=True,
        ),
    )
    if not output_text.strip():
        return

    if args.mode == "listings":
        body = extract_block(output_text, "csv")
        if body:
            LISTINGS_OUT.write_text(body, encoding="utf-8")
            rows = len(body.splitlines()) - 1
            print(f"\nSaved {LISTINGS_OUT} ({rows} variant rows).")
            print("Import via Shopify Admin → Products → Import → upload this CSV.")
        else:
            print("\nNo ```csv block found. Check the streamed output above.")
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
