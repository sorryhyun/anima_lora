#!/usr/bin/env python3
"""Turbo distillation (``make turbo``); the loop is ``library.anima.turbo.loop``.

python -m scripts.distill_turbo.distill [--config configs/methods/turbo.toml] ...
"""

import logging

from library.runtime.allocator import default_expandable_segments
from library.runtime.proc import no_window_main


@no_window_main
def main() -> None:
    # Before the first CUDA allocation: without it long runs die of fragmentation (an OOM
    # on a small alloc with free memory reported).
    if default_expandable_segments():
        print(
            "PYTORCH_CUDA_ALLOC_CONF defaulted to expandable_segments:True "
            "(opt out: ANIMA_EXPANDABLE_SEGMENTS=0)",
            flush=True,
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    from library.anima.turbo.loop import main as run

    run()


if __name__ == "__main__":
    main()
