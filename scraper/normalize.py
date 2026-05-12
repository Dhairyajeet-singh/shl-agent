"""
Normalize the raw SHL catalog JSON into a clean, queryable record list.

Run once: `python scraper/normalize.py`
Reads:    data/catalog_raw.json
Writes:   data/catalog.json

Each output record has the schema needed for the rest of the app:
    {
      "entity_id":      str,
      "name":           str,
      "url":            str,
      "description":    str,
      "test_type":      str,    # single letter A/B/C/D/E/K/P/S
      "test_type_full": str,    # human-readable category
      "categories":     [str],  # full list if assessment spans multiple
      "job_levels":     [str],
      "languages":      [str],
      "duration_minutes": int | None,
      "remote_testing": bool,
      "adaptive":       bool,
    }

Design note:
    SHL's public taxonomy uses single-letter codes (A/B/C/D/E/K/P/S) which the
    spec's example response uses ("test_type": "K"). The raw JSON only has the
    full category names under "keys", so we map them here. Mapping is fixed —
    not data-driven — because the taxonomy is small and stable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# SHL's published single-letter taxonomy → full name
# (Source: SHL product catalog legend on shl.com)
CATEGORY_TO_LETTER: dict[str, str] = {
    "Ability & Aptitude":             "A",
    "Biodata & Situational Judgment": "B",
    "Competencies":                   "C",
    "Development & 360":              "D",
    "Assessment Exercises":           "E",
    "Knowledge & Skills":             "K",
    "Personality & Behavior":         "P",
    "Simulations":                    "S",
}

# When an assessment spans multiple categories, we need a deterministic
# primary one for the `test_type` field. Priority reflects which category
# is most diagnostic of the assessment's purpose. Tunable.
LETTER_PRIORITY: list[str] = ["K", "S", "A", "P", "B", "C", "D", "E"]


def parse_duration(raw: str) -> int | None:
    """
    Extract minutes as int from the duration field.
    Examples seen: "30 minutes", "7 minutes", "" (empty), "Approximate Completion Time in minutes = 30"
    """
    if not raw:
        return None
    # Find first integer in the string
    m = re.search(r"\d+", raw)
    if not m:
        return None
    try:
        n = int(m.group(0))
        # Sanity: realistic test durations are 1-300 minutes
        if 1 <= n <= 300:
            return n
    except ValueError:
        pass
    return None


def yes_no_to_bool(raw: str) -> bool:
    return str(raw).strip().lower() == "yes"


def pick_primary_test_type(categories: list[str]) -> tuple[str, str]:
    """
    Given the list of category names from `keys`, pick a single primary
    (letter, full_name) pair. Falls back to the first one if no priority match
    (shouldn't happen with current data, but defensive).
    """
    if not categories:
        # Shouldn't occur — every row in this dataset has at least one key —
        # but we degrade gracefully rather than crash.
        return ("K", "Knowledge & Skills")

    letters_present = {
        CATEGORY_TO_LETTER[c]: c
        for c in categories
        if c in CATEGORY_TO_LETTER
    }
    if not letters_present:
        return ("K", "Knowledge & Skills")

    for letter in LETTER_PRIORITY:
        if letter in letters_present:
            return (letter, letters_present[letter])

    # All categories matched but none were in priority list — pick any
    letter, full = next(iter(letters_present.items()))
    return (letter, full)


def normalize_record(raw: dict) -> dict:
    """Transform one raw SHL entry into our internal schema."""
    categories = raw.get("keys", []) or []
    primary_letter, primary_full = pick_primary_test_type(categories)

    return {
        "entity_id":        str(raw["entity_id"]),
        "name":             raw["name"].strip(),
        "url":              raw["link"].strip(),
        "description":      raw.get("description", "").strip(),
        "test_type":        primary_letter,
        "test_type_full":   primary_full,
        "categories":       categories,
        "job_levels":       raw.get("job_levels", []) or [],
        "languages":        raw.get("languages", []) or [],
        "duration_minutes": parse_duration(raw.get("duration", "")),
        "remote_testing":   yes_no_to_bool(raw.get("remote", "")),
        "adaptive":         yes_no_to_bool(raw.get("adaptive", "")),
    }


def normalize_catalog(raw_path: Path, out_path: Path) -> list[dict]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    records = [normalize_record(r) for r in raw]

    # Drop any record missing the absolute essentials. Defensive — current
    # data passes — but keeps downstream code safe.
    records = [
        r for r in records
        if r["name"] and r["url"] and r["description"]
    ]

    # Stable sort by name for reproducibility (BM25 / embedding indices
    # become order-sensitive on ties otherwise).
    records.sort(key=lambda r: r["name"].lower())

    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return records


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "catalog_raw.json"
    out_path = project_root / "data" / "catalog.json"

    records = normalize_catalog(raw_path, out_path)

    # Sanity-check report
    from collections import Counter
    by_type = Counter(r["test_type"] for r in records)
    print(f"Normalized {len(records)} records → {out_path}")
    print("Test-type distribution (primary):")
    for letter, count in by_type.most_common():
        full = next(
            (full for full, l in CATEGORY_TO_LETTER.items() if l == letter),
            "?",
        )
        print(f"  {letter}  {count:4d}  {full}")

    # URL sanity
    bad_urls = [r["name"] for r in records if not r["url"].startswith("https://www.shl.com/")]
    if bad_urls:
        print(f"\nWARNING: {len(bad_urls)} records have non-SHL URLs:")
        for n in bad_urls[:5]:
            print(f"  - {n}")


if __name__ == "__main__":
    main()
