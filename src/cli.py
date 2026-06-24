"""Unified CLI: volleyball-clip person | ball | both."""

from __future__ import annotations

import argparse
import sys


def _person_argv(argv: list[str]) -> list[str]:
    return ["--input"] + argv if argv and not argv[0].startswith("-") else argv


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="volleyball-clip",
        description="Clip volleyball training videos by person, ball, or both.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "person",
        help="Keep segments with at least one person (YOLO)",
        add_help=False,
    )
    sub.add_parser(
        "ball",
        help="Keep segments with ball on screen (ONNX)",
        add_help=False,
    )
    sub.add_parser(
        "both",
        help="Keep segments with person AND ball on original timeline",
        add_help=False,
    )

    args, remainder = parser.parse_known_args()

    if args.command == "person":
        from main import main as person_main

        sys.argv = ["volleyball-clip-person"] + remainder
        return person_main()
    if args.command == "ball":
        from main_ball import main as ball_main

        sys.argv = ["volleyball-clip-ball"] + remainder
        return ball_main()
    if args.command == "both":
        from main_both import main as both_main

        sys.argv = ["volleyball-clip-both"] + remainder
        return both_main()

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
