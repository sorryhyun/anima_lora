#!/usr/bin/env python3
"""Add your own loss term to a normal training run, without editing the trainer.

A `MethodAdapter` (`library/training/method_adapter.py`) is a class the trainer calls at
fixed points of a step. This one adds a loss on the spatial gradients of the predicted
velocity (its error between neighbouring latent pixels), a stand-in for your own term.
It has not been tuned or shown to help.

Three things make a term reach the loss:

  1. `on_network_built` sets `ctx.network._adapter_terms_on = True`.
  2. `extra_forwards` returns `{"adapter_terms": {name: scalar}}`, already weighted. It
     runs inside the step's autocast and grad scope, right after the DiT forward.
  3. The run names the class: `method_adapters = "package.module:Class"`, with its
     settings in `method_adapter_args = "key=value;key=value"`.

    # `make lora` plus the term; further arguments go to train.py
    python examples/15_custom_loss_adapter.py --weight 0.1 --max_train_epochs 8

This script names the class through `__main__`, which only works for its own process. For
`make lora` or the daemon, put the class in an importable module and set the two keys in
the method TOML. Only `networks.lora_anima` reads them, so a method on another network
(EasyControl) is refused. Other hooks: `prime_for_forward` (read the batch before the forward),
`after_backward` (touch `.grad`), `validation_baselines`.

Prereqs: `make download-models` and `make preprocess`.
"""

from __future__ import annotations

import argparse

import torch

from anima_lora.config import load_method_preset
from library.training.method_adapter import (
    ForwardArtifacts,
    MethodAdapter,
    SetupCtx,
    StepCtx,
)


def spatial_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE between the horizontal and vertical finite differences of two maps."""
    error = pred.float() - target.float()
    return error.diff(dim=-1).pow(2).mean() + error.diff(dim=-2).pow(2).mean()


class SpatialGradientLoss(MethodAdapter):
    name = "spatial_gradient"
    # Reads only this step's own tensors, so any latent grid works.
    sigma_demote_safe = True

    def on_network_built(self, ctx: SetupCtx) -> None:
        self.weight = float(ctx.network._ext_adapter_args.get("weight", 0.1))
        self.last: torch.Tensor | None = None
        ctx.network._adapter_terms_on = self.weight > 0

    def extra_forwards(self, ctx: StepCtx, primary: ForwardArtifacts) -> dict | None:
        # Validation reports the plain flow-matching loss.
        if not primary.is_train or self.weight <= 0:
            return None
        # model_pred is 5D (B, C, 1, H, W) here; noise and latents are 4D.
        loss = spatial_gradient_loss(
            primary.model_pred.squeeze(2), primary.noise - primary.latents
        )
        self.last = loss.detach()
        return {"adapter_terms": {self.name: self.weight * loss}}

    def metrics(self, ctx) -> dict:
        """Logged beside the trainer's own scalars."""
        return {} if self.last is None else {f"loss/{self.name}": self.last.item()}


def training_argv(opts: argparse.Namespace, extra_argv: list[str]) -> list[str]:
    merged = load_method_preset(
        opts.method, opts.preset, methods_subdir=opts.methods_subdir
    )
    module = opts.network_module or merged.get("network_module")
    if module != "networks.lora_anima":
        raise SystemExit(
            f"--method {opts.method} trains {module}, which does not read "
            "`method_adapters`: the loss would never run. Use a networks.lora_anima method."
        )
    return [
        *("--method", opts.method, "--preset", opts.preset),
        *("--methods_subdir", opts.methods_subdir, "--network_module", module),
        *extra_argv,
        # On the command line this replaces the config's list, so that goes in first.
        "--network_args",
        *(merged.get("network_args") or []),
        *opts.network_args,
        f"method_adapters={__name__}:{SpatialGradientLoss.__name__}",
        f"method_adapter_args=weight={opts.weight}",
    ]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--method", default="lora")
    p.add_argument("--preset", default="default")
    p.add_argument("--methods_subdir", default="methods")
    p.add_argument("--network_module", help="default: the config's")
    p.add_argument("--weight", type=float, default=0.1)
    p.add_argument(
        "--network_args", nargs="*", default=[], help="further key=value network args"
    )
    opts, extra_argv = p.parse_known_args()

    from anima_lora.training import main as train_main

    train_main(training_argv(opts, extra_argv))


if __name__ == "__main__":
    main()
