"""Allow python -m kleene in the same environment as the observed service."""

from kleene.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
