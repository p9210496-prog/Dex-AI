"""Disabled legacy validator.

This module used an older source schema and could emit verified.jsonl without
the current license approval and strict content-exclusion workflow.
Use training/dataset/tier1_import.py followed by training/build_corpus.py.
"""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raise SystemExit(
        "Legacy validator disabled for safety. Use the Tier 1 importer, "
        "manual rights review, and approval-gated training/build_corpus.py."
    )


if __name__ == "__main__":
    main()
