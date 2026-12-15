"""Disabled legacy corpus importer.

This module is intentionally disabled because its old direct-download path did
not require the current per-record rights approval and strict content gates.
Use training/dataset/tier1_import.py for candidate preflight, then
training/build_corpus.py after explicit record-level approval.
"""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raise SystemExit(
        "Legacy source importer disabled for safety. Use "
        "training/dataset/tier1_import.py and the approval-gated "
        "training/build_corpus.py workflow."
    )


if __name__ == "__main__":
    main()
