#!/usr/bin/env python3
"""Scrape OpenAI's standard API pricing table into a JSON file the router can read.

Fetches the pricing page as markdown (the site serves it when asked with
`Accept: text/markdown`), parses the "Standard pricing data" table, and writes:

    {
      "source": "<url>",
      "fetched_at": "<ISO 8601 UTC>",
      "models": {
        "gpt-5.4-mini": {"prompt": 0.75, "completion": 4.5},
        ...
      }
    }

`prompt` and `completion` are USD per 1M tokens for the short-context tier
(the "Short context input" / "Short context output" columns). Long-context,
batch, flex and priority prices are not used. Model IDs are taken from the
table as written, with any context qualifier such as " (<272K context
length)" removed.

Usage:
    python3 scripts/fetch_openai_prices.py [-o openai-prices.json]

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

URL = "https://developers.openai.com/api/docs/pricing"
HEADING = "### standard pricing data"
MIN_MODELS = 5  # the standard table lists 25+; fewer means the layout changed


def fetch(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"Accept": "text/markdown", "User-Agent": "Mozilla/5.0 (price-scraper)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def standard_tables(markdown: str) -> list[list[list[str]]]:
    """Every markdown table in the '### Standard pricing data' section.

    The section runs until the next '###' heading. The page splits it into
    several tables (different column layouts), so all of them are returned.
    """
    lines = markdown.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == HEADING)
    except StopIteration:
        raise ValueError("no '### Standard pricing data' heading on the page")

    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("### "):
            break  # next section
        if stripped.startswith("|"):
            current.append([cell.strip() for cell in stripped.strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)

    tables = [t for t in tables if len(t) >= 3]
    if not tables:
        raise ValueError("no tables found under the standard pricing heading")
    return tables


def clean_model(cell: str) -> str:
    """'gpt-5.5 (<272K context length)' -> 'gpt-5.5'. Strips links and tags too."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cell)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s*\(.*?\)", "", text)
    return text.strip().strip("`*").strip()


def dollars(cell: str) -> float | None:
    """'$2.50' -> 2.5. Returns None for cells without a price (e.g. '-')."""
    text = re.sub(r"<[^>]+>", "", cell)
    match = re.search(r"\$([\d.]+)", text)
    return float(match.group(1)) if match else None


def column_index(header: list[str], *names: str) -> int | None:
    """Index of the first header cell matching one of `names` exactly (case-insensitive)."""
    for name in names:
        if name in header:
            return header.index(name)
    return None


def parse_models(markdown: str) -> dict[str, dict[str, float]]:
    models: dict[str, dict[str, float]] = {}
    for table in standard_tables(markdown):
        header = [h.lower() for h in table[0]]
        model_col = column_index(header, "model")
        # Layouts differ: the first table says "Short context input/output",
        # the others just "Input"/"Output". Both are the standard (short-context) tier.
        input_col = column_index(header, "short context input", "input")
        output_col = column_index(header, "short context output", "output")
        if model_col is None or input_col is None or output_col is None:
            continue  # not a price table we understand (e.g. a different section)

        for row in table[2:]:  # table[1] is the |---| separator
            if len(row) <= max(model_col, input_col, output_col):
                continue
            name = clean_model(row[model_col])
            prompt = dollars(row[input_col])
            completion = dollars(row[output_col])
            if not name or prompt is None or completion is None:
                continue
            # A model can appear in several tables; the first one wins.
            models.setdefault(name, {"prompt": prompt, "completion": completion})

    if len(models) < MIN_MODELS:
        raise ValueError(f"only parsed {len(models)} models; expected at least {MIN_MODELS}")
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--out", default="openai-prices.json", help="output file (default: %(default)s)")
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
