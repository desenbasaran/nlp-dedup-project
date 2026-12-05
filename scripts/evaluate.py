"""Evaluate a checkpoint with the common protocol.

Expected inputs: Checkpoint, fixed held-out data and duplicated/unique passage selections.
Expected outputs: Held-out perplexity, validation loss and passage-loss metrics.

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
