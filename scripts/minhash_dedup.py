"""Identify near-duplicate documents with MinHash and LSH.

Expected inputs: Shared corpus, shingling, LSH and Jaccard threshold settings.
Expected outputs: Deduplicated corpus, traceable removed records, counts and manifest.

TODO: Implement and validate on small synthetic or pilot data.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Path to a future JSON configuration")
    parser.parse_args()
    raise SystemExit("Not implemented: this script is a scaffold.")


if __name__ == "__main__":
    main()
