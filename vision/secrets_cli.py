"""Manage VISION credentials without displaying secret values."""

from __future__ import annotations

import argparse
import getpass
import sys

from vision.secrets import (
    SECRET_NAMES,
    SecretStoreError,
    delete_secret,
    get_secret,
    set_secret,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("set", "check", "delete"):
        command = commands.add_parser(action)
        command.add_argument("name", choices=sorted(SECRET_NAMES))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "set":
            value = getpass.getpass(f"Enter {args.name}: ")
            confirmation = getpass.getpass("Confirm secret: ")
            if value != confirmation:
                raise ValueError("The entered values did not match.")
            set_secret(args.name, value)
            print(f"Saved {args.name} in Windows Credential Manager.")
        elif args.command == "check":
            state = "set" if get_secret(args.name) else "not set"
            print(f"{args.name}: {state}")
        elif args.command == "delete":
            delete_secret(args.name)
            print(f"Deleted {args.name} from Windows Credential Manager.")
    except (SecretStoreError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
