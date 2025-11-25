"""
Command-line interface for the twitter_sentiment package.

The CLI will expose training and prediction commands in future stories.
"""

import sys


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI entry point placeholder."""
    _ = argv or sys.argv[1:]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
