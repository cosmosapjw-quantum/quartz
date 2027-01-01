"""UCI with a pin on the two-generation smoke campaign and server revision."""

from contextlib import ExitStack, redirect_stdout
import sys
from unittest.mock import patch
from . import a6_play as a, a6_cycle as q, a6_field as field, a6_uci as uci


def main():
    with (
        redirect_stdout(sys.stderr),
        ExitStack() as st,
        patch.object(a, "binary", q.wire),
    ):
        _, assets = field.latest()
        uci.serve(sys.stdin, sys.__stdout__, lambda: uci.Native(st, assets["child"]))


if __name__ == "__main__":
    main()
