"""Sample a shared source corpus and held-out set.

Expected inputs: Source shard manifest, sampling configuration, tokenizer and seed.
Expected outputs: Document-level data, split and provenance manifests, checksums and token counts.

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
