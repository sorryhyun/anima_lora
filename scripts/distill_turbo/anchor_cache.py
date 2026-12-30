#!/usr/bin/env python3
"""Build a turbo anchor target cache; flags and work in ``library.anima.turbo.anchor_cache``."""

import logging

from library.runtime.proc import no_window_main


@no_window_main
def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    from library.anima.turbo.anchor_cache import main as run

    run()


if __name__ == "__main__":
    main()
