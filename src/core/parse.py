"""
Parse VT0e-n.txt (IVTFF EvaT 2.0) into sentences and per-token metadata.

Outputs:
  data/sentences.json  — list of token lists, one per text line
  data/metadata.csv    — one row per token occurrence
"""

import re
import json
import csv
import os
from pathlib import Path

INPUT = "VT0e-n.txt"
OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)

SECTION_MAP = {
    "H": "Herbal",
    "A": "Astronomical",
    "B": "Balneological",
    "Z": "Zodiac",
    "C": "Cosmological",
    "S": "Stars",
    "T": "Text-only",
}

HEADER_RE = re.compile(r"^<(f\d+[rv]\*?)>\s+<!")
FLAG_RE = re.compile(r"\$(\w+)=(\S+)")
TEXT_RE = re.compile(r"^<(f\d+[rv]\*?\.\S+?)>\s+(.*)")
FOLIO_RE = re.compile(r"^f(\d+)([rv])")


def parse_folio_index(folio_id: str) -> float:
    """Map folio ID like 'f10r' to a numeric position for normalization later."""
    m = FOLIO_RE.match(folio_id)
    if not m:
        return 0.0
    n = int(m.group(1))
    side = 0 if m.group(2) == "r" else 1
    return n * 2 + side


def parse_flags(line: str) -> dict:
    return {k: v for k, v in FLAG_RE.findall(line)}


def tokenize(text: str) -> list[str]:
    """Split dot-separated EVA text into clean lowercase tokens."""
    tokens = []
    for raw in text.strip().split("."):
        t = raw.strip().lower()
        if t and re.fullmatch(r"[a-z]+", t):
            tokens.append(t)
    return tokens


def parse(path: str):
    sentences = []
    metadata_rows = []

    current_meta = {
        "folio": "unknown",
        "quire": "?",
        "section": "Unknown",
        "language": "?",
        "folio_idx": 0.0,
    }
    line_idx = 0

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip()

            if line.startswith("#") or not line.strip():
                continue

            if HEADER_RE.match(line):
                folio_match = re.match(r"^<(f\d+[rv]\*?)>", line)
                folio_id = folio_match.group(1) if folio_match else "unknown"
                flags = parse_flags(line)
                current_meta = {
                    "folio": folio_id,
                    "quire": flags.get("Q", "?"),
                    "section": SECTION_MAP.get(flags.get("I", ""), "Unknown"),
                    "language": flags.get("L", "?"),
                    "folio_idx": parse_folio_index(folio_id),
                }
                continue

            m = TEXT_RE.match(line)
            if not m:
                continue

            text = m.group(2)
            tokens = tokenize(text)
            if not tokens:
                continue

            sentences.append(tokens)
            for tok_idx, token in enumerate(tokens):
                metadata_rows.append({
                    "word": token,
                    "folio": current_meta["folio"],
                    "quire": current_meta["quire"],
                    "section": current_meta["section"],
                    "language": current_meta["language"],
                    "folio_idx": current_meta["folio_idx"],
                    "line_idx": line_idx,
                    "token_idx": tok_idx,
                })
            line_idx += 1

    return sentences, metadata_rows


def main():
    print(f"Parsing {INPUT}...")
    sentences, metadata_rows = parse(INPUT)

    sentences_path = OUT_DIR / "sentences.json"
    with open(sentences_path, "w") as f:
        json.dump(sentences, f)
    print(f"  {len(sentences):,} sentences → {sentences_path}")

    metadata_path = OUT_DIR / "metadata.csv"
    with open(metadata_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "word", "folio", "quire", "section", "language",
            "folio_idx", "line_idx", "token_idx",
        ])
        writer.writeheader()
        writer.writerows(metadata_rows)
    print(f"  {len(metadata_rows):,} token occurrences → {metadata_path}")

    total_vocab = len({r["word"] for r in metadata_rows})
    print(f"  {total_vocab:,} unique word types")


if __name__ == "__main__":
    main()
