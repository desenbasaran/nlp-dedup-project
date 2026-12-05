"""Train a language model under a fixed processed-token budget.

Expected inputs: Resolved experiment, data, model and training configurations; optional checkpoint.
Expected outputs: Loss records and resumable checkpoints including optimizer, scheduler, token count, progress, RNG and data iteration state.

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
