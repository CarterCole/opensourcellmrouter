#!/usr/bin/env python3
"""Scrape Anthropic's model pricing table into a JSON file the router can read.

Fetches the pricing page as markdown (the site serves it when asked with
`Accept: text/markdown`), parses the "Model pricing" table, and writes:

    {
      "source": "<url>",
      "fetched_at": "<ISO 8601 UTC>",
      "models": {
        "claude-opus-5-5": {"prompt": 4.0, "completion": 20.0},
        ...
      }
    }

Retired models are skipped. `prompt` and `completion` are USD per 1M tokens (base input and output
prices, without cache or batch multipliers). Models are keyed by their API
ID, derived from the display name ("Claude Opus 5.5" -> "claude-opus-5-5").

Usage:
    python3 scripts/fetch_anthropic_prices.py [-o anthropic-prices.json]

Standard library only. Exits non-zero if the page can't be fetched or the
table doesn't parse, so a broken scrape never overwrites the file with
partial data.
"""

import argparse
import datetime
import json
import re
import sys
import urllib.request

URL = "https://platform.claude.com/docs/en/about-claude/pricing"
MIN_MODELS = 10  # the page lists 20+; fewer means the layout changed


def fetch(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"Accept": "text/markdown", "User-Agent": "Mozilla/5.0 (price-scraper)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def pricing_table_rows(markdown: str) -> list[list[str]]:
    """Cells of the first table under the '## Model pricing' heading."""
    lines = markdown.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "## model pricing")
    except StopIteration:
        raise ValueError("no '## Model pricing' heading on the page")

    rows: list[list[str]] = []
    in_table = False
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("|"):
            in_table = True
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
        elif in_table:
            break  # first blank or non-table line after the table ends it
    if len(rows) < 3:
        raise ValueError("pricing table not found under '## Model pricing'")
    return rows


def clean_name(cell: str) -> str:
    """'Claude Mythos 5.2 ([limited availability](https://...))' -> 'Claude Mythos 5.2'."""
    # Qualifiers are links wrapped in parentheses, e.g. "([retired, except on ...](url))".
    # Their link text can contain parentheses itself, so drop the whole group first.
    text = re.sub(r"\s*\(\[[^\]]*\]\([^)]*\)\)", "", cell)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # any remaining links -> text
    text = re.sub(r"\(.*?\)", "", text)  # drop plain parenthesised qualifiers
    return " ".join(text.split())


def api_id(display_name: str) -> str:
    return re.sub(r"[\s.]+", "-", display_name.strip().lower())


def dollars(cell: str) -> float | None:
    """'$2 / MTok<sup>3</sup>' -> 2.0. Returns None for cells without a price."""
    text = re.sub(r"<sup>.*?</sup>", "", cell)
    match = re.search(r"\$([\d.]+)", text)
    return float(match.group(1)) if match else None


def parse_models(markdown: str) -> dict[str, dict[str, float]]:
    rows = pricing_table_rows(markdown)
    header = [h.lower() for h in rows[0]]
    try:
        input_col = next(i for i, h in enumerate(header) if h.startswith("base input"))
        output_col = next(i for i, h in enumerate(header) if h.startswith("output"))
    except StopIteration:
        raise ValueError(f"unexpected table columns: {rows[0]}")

    models: dict[str, dict[str, float]] = {}
    for row in rows[2:]:  # rows[1] is the |---| separator
        if len(row) <= max(input_col, output_col):
            continue
        raw_name = row[0]
        # Tiered rows (e.g. "Claude Haiku 5.5 (for prompts over 100,000 tokens)")
        # are a different price for the same model; keep only the base tier.
        if "over" in raw_name.lower():
            continue
        # Retired models are marked "(retired, except on ...)" and can't be called
        # on the first-party API, so their prices would never be used.
        if "retired" in raw_name.lower():
            continue
        prompt = dollars(row[input_col])
        completion = dollars(row[output_col])
        name = clean_name(raw_name)
        if not name or prompt is None or completion is None:
            continue
        models[api_id(name)] = {"prompt": prompt, "completion": completion}

    if len(models) < MIN_MODELS:
        raise ValueError(f"only parsed {len(models)} models; expected at least {MIN_MODELS}")
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--out", default="anthropic-prices.json", help="output file (default: %(default)s)")
    parser.add_argument("--url", default=URL, help="pricing page URL (default: %(default)s)")
    args = parser.parse_args()

    try:
        markdown = fetch(args.url)
        models = parse_models(markdown)
    except Exception as err:  # noqa: BLE001 - report any failure and leave the old file alone
        print(f"error: {err}", file=sys.stderr)
        return 1

    payload = {
        "source": args.url,
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": dict(sorted(models.items())),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"wrote {len(models)} models to {args.out}")
    for name, price in payload["models"].items():
        print(f"  {name:<22} input ${price['prompt']:<7} output ${price['completion']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
