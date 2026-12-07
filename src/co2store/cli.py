from __future__ import annotations
from pathlib import Path


def main(argv=None) -> None:
    from .evidence import run_evidence
    run_evidence()


if __name__ == "__main__":
    main()
