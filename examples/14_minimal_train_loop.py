#!/usr/bin/env python3
"""A whole LoRA training loop in one file, for trying out an idea.

`06_frozen_dit_training_build.py` stops once the model is ready; this one goes on to
data, loss, optimizer and save. Copy it when the idea changes the loop itself (the
objective, the σ schedule, several forwards per step). When the idea is only an extra
loss term on the normal training run, `15_custom_loss_adapter.py` is less work and
keeps everything `make lora` does.

    python examples/14_minimal_train_loop.py --steps 200
    make daemon-run ARGS="examples/14_minimal_train_loop.py --steps 200"

`training_loss` is the part to edit. The rest is what any Anima loop needs:

  - latents are 4D in the cache and 5D `(B, C, 1, H, W)` at the DiT;
  - cached text embeddings are already max-padded: never trim or mask them;
  - `make_batch_sampler` keeps a batch at one resolution;
  - compile runs after `apply_to`, on one dynamic-length graph.

Left out on purpose, so a result here is not comparable to a `make lora` run: the fp32
stream, channel scaling, the adaln rows, caption dropout, LR schedule, EMA, resume,
validation. The output is a normal LoRA (`examples/01_generate.py --lora_weight …`).

Prereqs: `make download-models` and `make preprocess`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from library.anima import weights as anima_weights
from library.datasets.cache import CachedDataset, make_cached_collate
from library.env import default_checkpoints, resolve_under_home
from library.io.cache import get_latent_resolution
from library.runtime.dit_setup import (
    compile_dit_blocks_for_pool,
    place_dit_for_training,
)
from library.training.forward import (
    from_dit_5d,
    make_padding_mask,
    renoise,
    sample_sigma,
    to_dit_5d,
)
from networks.lora_anima.factory import create_network

# env ANIMA_DIT (incl. a project-root `.env`) → configs/base.toml → fallback.
DIT = default_checkpoints().dit


def training_loss(
    dit, latents: torch.Tensor, crossattn_emb: torch.Tensor
) -> torch.Tensor:
    """Rectified-flow matching: predict the velocity `noise - latents` at a random σ."""
    noise = torch.randn_like(latents)
    sigma = sample_sigma(
        latents.shape[0], sigmoid_scale=1.0, device=latents.device, dtype=latents.dtype
    )
    noisy = to_dit_5d(renoise(latents, sigma, noise))
    # Gradient checkpointing needs an input that requires grad to reach the LoRA.
    noisy.requires_grad_(True)
    velocity = dit(
        noisy,
        sigma,
        crossattn_emb,
        padding_mask=make_padding_mask(latents, crossattn_emb.dtype),
    )
    return torch.nn.functional.mse_loss(from_dit_5d(velocity).float(), noise - latents)


def attach_lora(dit, dim: int, alpha: float):
    """A fresh LoRA on a frozen DiT; only the adapter requires grad."""
    network = create_network(
        multiplier=1.0,
        network_dim=dim,
        network_alpha=alpha,
        vae=None,
        text_encoders=[],
        unet=dit,
    )
    network.apply_to(
        text_encoders=[], unet=dit, apply_text_encoder=False, apply_unet=True
    )
    # apply_to registers the LoRA modules on the DiT: freeze all, then re-enable them.
    dit.requires_grad_(False)
    network.prepare_grad_etc(None, dit)
    return network


def token_counts(dataset: CachedDataset) -> set[int]:
    """The DiT sequence lengths of the cached set, which bound the compiled graph.
    One token is a 2×2 latent patch."""
    counts = set()
    for resolution in {get_latent_resolution(npz) for npz, _te in dataset.samples}:
        a, b = resolution.split("x")
        counts.add((int(a) // 2) * (int(b) // 2))
    return counts


def train(
    dit, network, loader, *, steps: int, lr: float, device: torch.device
) -> list[float]:
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr)
    losses: list[float] = []
    while len(losses) < steps:
        for batch in loader:
            latents = batch["latents"].to(device, torch.float32)
            crossattn_emb = batch["crossattn_emb"].to(device, torch.bfloat16)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = training_loss(dit, latents, crossattn_emb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if len(losses) % 10 == 0 or len(losses) == 1:
                recent = losses[-10:]
                print(
                    f"step {len(losses)}/{steps}  loss {sum(recent) / len(recent):.4f}",
                    flush=True,
                )
            if len(losses) >= steps:
                break
    return losses


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data_dir", default="post_image_dataset/lora")
    p.add_argument("--out", default="output/ckpt/example_14.safetensors")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--network_dim", type=int, default=16)
    p.add_argument("--network_alpha", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    opts = p.parse_args()

    torch.manual_seed(opts.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CachedDataset(
        str(resolve_under_home(opts.data_dir)),
        batch_size=opts.batch_size,
        need_pooled=False,
    )
    if not dataset.samples:
        raise SystemExit(f"no cached pairs in {opts.data_dir}: run `make preprocess`")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=dataset.make_batch_sampler(seed=opts.seed),
        collate_fn=make_cached_collate(),
        num_workers=2,
    )

    dit = anima_weights.load_anima_model(
        device=device,
        dit_path=DIT,
        attn_mode="torch",
        loading_device=device,
        dit_weight_dtype=torch.bfloat16,
    )
    network = attach_lora(dit, opts.network_dim, opts.network_alpha)
    network.to(device, torch.float32)
    place_dit_for_training(dit, device)
    dit.enable_gradient_checkpointing()
    dit.train()  # Block.forward gates checkpointing on self.training
    compile_dit_blocks_for_pool(
        dit, token_counts(dataset), enabled=opts.compile, grad_ckpt=True
    )

    train(dit, network, loader, steps=opts.steps, lr=opts.lr, device=device)

    out = Path(resolve_under_home(opts.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    network.save_weights(
        str(out),
        torch.bfloat16,
        {
            "ss_network_module": "networks.lora_anima",
            "ss_network_dim": str(opts.network_dim),
            "ss_network_alpha": str(opts.network_alpha),
        },
    )
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
