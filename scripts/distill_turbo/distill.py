"""Turbo distillation main loop: DP-DMD (diversity-preserved DMD).

Usage:
    python -m scripts.distill_turbo.distill [--config configs/methods/turbo.toml] ...

Per iteration: teacher K-step anchor → step 0 regressed on it → student rollout to
a refinement step with the DMD gradient on its x0-prediction → fake/critic update.
``dmd.p_last`` sets how often that step is the last one, and ``dmd.band`` keeps the
DM and fake levels inside its σ interval.
``dpdmd.anchor_only`` runs the step-0 regression alone. ``run_loop`` consumes the
``RunContext`` that :mod:`scripts.distill_turbo.setup` builds.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path

from library.runtime.proc import no_window_main
from library.runtime.allocator import default_expandable_segments

# train.py's allocator default, before the first CUDA allocation: without it long
# runs die of fragmentation (an OOM on a small alloc with free memory reported).
# print: no logging handler exists yet.
if default_expandable_segments():
    print(
        "PYTORCH_CUDA_ALLOC_CONF defaulted to expandable_segments:True "
        "(opt out: ANIMA_EXPANDABLE_SEGMENTS=0)",
        flush=True,
    )

import torch

from library.anima.uncond import uncond_for_batch
from library.config.resolved import load_toml
from library.runtime.progress import run_scope

from .config import TurboConfig, build_argparser, resolve_config
from .context import Batch, RunContext
from .diversity import run_diversity_validation
from .metrics import write_scalars
from .resume import resume_path_for, save_resume_state
from .setup import build_run
from .steps import (
    ClippedGradMean,
    anchor_only_loss,
    clip_or_norm,
    dmd_surrogate,
    draw_grad_step,
    fake_update,
    grad_step_band,
    student_rollout,
    teacher_anchor,
)

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


@no_window_main
def main():
    args = build_argparser().parse_args()
    cfg = resolve_config(args, load_toml(args.config))
    ctx = build_run(args, cfg)
    run_loop(ctx, cfg)


def run_loop(ctx: RunContext, cfg: TurboConfig) -> None:
    grad_mean = (
        ClippedGradMean(ctx.turbo.student_params(), cfg.grad_accum)
        if cfg.grad_accum > 1
        else None
    )
    step = ctx.start_step - 1  # final_step() stays valid if the loop is empty
    with run_scope(ctx.progress_sink, final_step=lambda: step + 1):
        for step in range(ctx.start_step, cfg.iterations):
            batch = ctx.next_batch()
            torch.compiler.cudagraph_mark_step_begin()
            if cfg.anchor_only:
                anchor_only_iteration(ctx, cfg, batch, step, grad_mean)
            else:
                dpdmd_iteration(ctx, cfg, batch, step, grad_mean)

            n = step + 1
            if n % cfg.log_interval == 0:
                _flush_logs(ctx, cfg, n)
            if ctx.val_cond is not None and n % cfg.validate_every_n_steps == 0:
                _validate(ctx, cfg, n)
            if n % cfg.save_every == 0 or n == cfg.iterations:
                _save(ctx, cfg, n)

    if ctx.grad_log is not None:
        ctx.grad_log.flush()  # the tail past the last log boundary
    if cfg.int8 != "off":
        from library.anima.int8 import finish_training

        finish_training()
    if ctx.writer is not None:
        ctx.writer.close()
    logger.info("turbo distillation complete.")


def _student_update(ctx: RunContext, cfg, grad_mean) -> torch.Tensor:
    """Clip, then step the student (every ``grad_accum``-th call) and its EMA.
    Returns the pre-clip gradient norm."""
    gn = clip_or_norm(ctx.turbo.student_params(), cfg.grad_clip)
    if grad_mean is None or grad_mean.add():
        lr_now = ctx.student_opt.param_groups[0]["lr"]
        ctx.student_opt.step()
        ctx.student_sched.step()
        if ctx.ema is not None:
            ctx.ema.step(lr_now / ctx.ema_lr_mean if ctx.ema_lr_mean else 1.0)
    ctx.student_opt.zero_grad(set_to_none=True)
    return gn


def _anchor(ctx: RunContext, cfg, batch: Batch, c_null: torch.Tensor):
    """(ε, v_target): from the anchor cache, or ε fresh and the teacher rolled from
    it (v_target None with div_weight 0)."""
    if batch.anchor_eps is not None:
        return batch.anchor_eps, batch.anchor_v
    eps = torch.randn_like(batch.latents)
    if cfg.div_weight == 0.0:
        return eps, None
    B = eps.shape[0]
    return eps, teacher_anchor(ctx, cfg, eps, batch.crossattn_emb, c_null, B)


def anchor_only_iteration(
    ctx: RunContext, cfg, batch: Batch, step: int, grad_mean
) -> None:
    """``dpdmd.anchor_only``: step 0 on the anchor regression alone."""
    c, B = batch.crossattn_emb, batch.latents.shape[0]
    c_null = uncond_for_batch(ctx.uncond_base, c)
    eps, v_target = _anchor(ctx, cfg, batch, c_null)
    div_loss = anchor_only_loss(ctx, eps, v_target, c, B)
    gn_student = _student_update(ctx, cfg, grad_mean)
    ctx.metrics.add_div(div_loss)
    ctx.metrics.add_grad_norms(gn_student, torch.zeros((), device=ctx.device))


def dpdmd_iteration(ctx: RunContext, cfg, batch: Batch, step: int, grad_mean) -> None:
    """One DP-DMD iteration: the anchored step 0, the rollout to a refinement step
    g (``draw_grad_step``), the DMD surrogate on its x_θ, the student update, then
    the fake. Under ``dmd.band`` the DM query and the fake levels lie in
    (σ_{g+1}, σ_g)."""
    c = batch.crossattn_emb
    B = batch.latents.shape[0]
    c_null = uncond_for_batch(ctx.uncond_base, c)
    eps, v_target = _anchor(ctx, cfg, batch, c_null)

    sigmas = ctx.student_sigmas
    g = draw_grad_step(len(sigmas) - 1, cfg.p_last)
    band = grad_step_band(sigmas, g) if cfg.band else None
    roll = student_rollout(ctx, cfg, eps, v_target, sigmas, g, c, B)
    x_pred = roll.x_pred

    progress = step / max(1, cfg.iterations - 1)
    dmd = dmd_surrogate(ctx, cfg, x_pred, c, c_null, B, band, progress)
    # The DMD surrogate on x_θ; the anchor term's gradient is already in .grad, and
    # grad_clip runs once on the sum.
    loss = (dmd.grad_signal * x_pred.float()).mean()
    # Under --grad_ckpt the rollout's student forwards recompute at this backward,
    # and the DM term left the view on 'fake'.
    if cfg.grad_ckpt:
        ctx.turbo.set_view("student")
    loss.backward()
    gn_student = _student_update(ctx, cfg, grad_mean)

    fake_loss, gn_fake = fake_update(ctx, cfg, x_pred, c, B, band)

    ctx.metrics.accumulate_per_step(
        fake_loss_mean_t=fake_loss,
        grad_signal=dmd.grad_signal,
        delta_dm=dmd.delta_dm,
        x_pred=x_pred,
        v_student=roll.v_first,
        tau_dm_e=dmd.tau_dm_e,
        v_real_cond_dm=dmd.v_real_cond_dm,
        v_fake_cond_dm=dmd.v_fake_cond_dm,
    )
    ctx.metrics.add_div(roll.div_loss)
    ctx.metrics.add_grad_norms(gn_student, gn_fake)
    if ctx.grad_log is not None:
        ctx.grad_log.add(step + 1, gn_student, gn_fake, dmd.tau_dm, roll.s_g, g)


def _flush_logs(ctx: RunContext, cfg, n: int) -> None:
    """One sync per log boundary: TensorBoard and the run's log."""
    m = ctx.metrics.flush(cfg.log_interval)
    writer = ctx.writer
    if writer is not None:
        write_scalars(writer, m, n, anchor_only=cfg.anchor_only)
        writer.add_scalar("train/student_lr", ctx.student_sched.get_last_lr()[0], n)
        if not cfg.anchor_only:
            writer.add_scalar("train/fake_lr", ctx.fake_sched.get_last_lr()[0], n)
    ctx.progress_sink.step(dataclasses.asdict(m), global_step=n)
    ctx.metrics.reset()
    ctx.tau_profile.write(writer, n)
    if ctx.grad_log is not None:
        ctx.grad_log.flush()


def _validate(ctx: RunContext, cfg, n: int) -> None:
    """DAVE same-prompt diversity probe on the held-out sample."""
    dm = run_diversity_validation(
        model=ctx.model,
        forward_fn=ctx.forward,
        student_sigmas=ctx.student_sigmas,
        crossattn_emb=ctx.val_cond,
        latent_shape=ctx.val_latent_shape,
        num_seeds=cfg.val_diversity_seeds,
        seed0=cfg.seed,
        device=ctx.device,
        dtype=ctx.dtype,
        clean_latent=ctx.val_clean,
    )
    if ctx.writer is not None:
        ctx.writer.add_scalar("val/div_ac_sim", dm.ac_sim, n)
        ctx.writer.add_scalar("val/div_dc_sim", dm.dc_sim, n)
        ctx.writer.add_scalar("val/div_gap", dm.gap, n)
        ctx.writer.add_scalar("val/div_xpred_ac_sim", dm.xpred_ac_sim, n)
        ctx.writer.add_scalar("val/fm_mse", dm.fm_mse, n)
    ctx.progress_sink.val(
        {
            "div_ac_sim": dm.ac_sim,
            "div_dc_sim": dm.dc_sim,
            "div_gap": dm.gap,
            "div_xpred_ac_sim": dm.xpred_ac_sim,
            "fm_mse": dm.fm_mse,
        },
        global_step=n,
        text=(
            f"diversity: AC sim {dm.ac_sim:.4f} (lower = more diverse)  "
            f"DC sim {dm.dc_sim:.4f}  gap {dm.gap:+.4f}  "
            f"x_pred AC sim {dm.xpred_ac_sim:.4f}  FM MSE {dm.fm_mse:.4f}"
        ),
    )


def _step_tag(step: int) -> str:
    """Checkpoint suffix: 1000 → ``1k``, 8000 → ``8k``, else the raw count."""
    return f"{step // 1000}k" if step % 1000 == 0 else str(step)


def _student_metadata(cfg: TurboConfig, ctx: RunContext, step: int) -> dict[str, str]:
    md: dict[str, str] = {}
    if cfg.int8 != "off":
        md["ss_int8_base"] = cfg.int8
        md["ss_int8_base_id"] = ctx.int8_base_id
    if cfg.stream != "bf16":
        md["ss_stream"] = cfg.stream
    if cfg.block_dtype != "bf16":
        md["ss_block_dtype"] = cfg.block_dtype
    md.update(
        ss_turbo_objective="dpdmd",
        ss_turbo_student_rank=str(cfg.student_rank),
        ss_turbo_student_alpha=str(cfg.student_alpha),
        ss_turbo_student_steps=str(cfg.student_steps),
        ss_turbo_teacher_cfg=str(cfg.teacher_cfg),
        ss_turbo_step=str(step),
        ss_turbo_flow_shift=str(cfg.flow_shift),
        ss_turbo_k_anchor=f"{cfg.k_anchor}/{cfg.teacher_anchor_steps}",
        ss_turbo_div_weight=str(cfg.div_weight),
        ss_turbo_lr_schedule=cfg.lr_schedule,
    )
    optional = {
        "ss_turbo_anchor_only": "1" if cfg.anchor_only else None,
        "ss_turbo_anchor_cache": (
            os.path.basename(os.path.normpath(cfg.anchor_cache))
            if cfg.anchor_cache
            else None
        ),
        "ss_turbo_grad_accum": str(cfg.grad_accum) if cfg.grad_accum > 1 else None,
        "ss_turbo_p_last": str(cfg.p_last) if cfg.p_last > 0 else None,
        "ss_turbo_band": "1" if cfg.band else None,
        "ss_turbo_dm_palette_weight": (
            str(cfg.dm_palette_weight) if cfg.dm_palette_weight != 1.0 else None
        ),
        "ss_turbo_dm_palette_schedule": (
            cfg.dm_palette_schedule
            if cfg.dm_palette_weight != 1.0 and cfg.dm_palette_schedule != "constant"
            else None
        ),
        "ss_turbo_lora_dtype": cfg.lora_dtype if cfg.lora_dtype != "bf16" else None,
        "ss_turbo_teacher_negative": cfg.teacher_negative or None,
    }
    if cfg.train_adaln:
        optional["ss_turbo_train_adaln"] = "1"
        if cfg.adaln_rank > 0:  # provenance; per-module rank lives in the file
            optional["ss_turbo_adaln_rank"] = str(cfg.adaln_rank)
    if cfg.train_adaln_down:
        optional["ss_turbo_train_adaln_down"] = "1"
    if cfg.train_final:
        optional["ss_turbo_train_final"] = "1"
    if cfg.student_init_weights:
        optional["ss_turbo_student_init_weights"] = os.path.basename(
            cfg.student_init_weights
        )
    md.update({k: v for k, v in optional.items() if v is not None})
    return md


def _save(ctx: RunContext, cfg: TurboConfig, n: int) -> None:
    """Step-tagged student (+ EMA) under ``<output_dir>/<output_name>/``; the final
    step also writes the bare ``<output_name>`` at the root, where inference and
    merge look. Every save but the last also rewrites the rolling resume bundle."""
    is_final = n == cfg.iterations
    metadata = _student_metadata(cfg, ctx, n)
    run_dir = Path(cfg.output_dir) / cfg.output_name
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(run_dir / f"{cfg.output_name}_{_step_tag(n)}.safetensors")]
    if is_final:
        paths.append(str(Path(cfg.output_dir) / f"{cfg.output_name}.safetensors"))
    for path in paths:
        ctx.turbo.save_student(path, dtype=torch.bfloat16, metadata=metadata)
        ctx.progress_sink.ckpt(global_step=n, path=path)
    ema = ctx.ema
    if ema is not None and ema.started:
        ema_md = {**metadata, **ema.metadata()}
        with ema.swapped_in():
            for path in paths:
                ema_path = path.removesuffix(".safetensors") + "_ema.safetensors"
                ctx.turbo.save_student(ema_path, dtype=torch.bfloat16, metadata=ema_md)
                logger.info(f"saved EMA checkpoint: {ema_path}")

    if not is_final:
        rp = resume_path_for(cfg.output_dir, cfg.output_name)
        save_resume_state(
            rp,
            step=n,
            cfg=cfg,
            turbo=ctx.turbo,
            student_opt=ctx.student_opt,
            fake_opt=ctx.fake_opt,
            student_sched=ctx.student_sched,
            fake_sched=ctx.fake_sched,
        )
        logger.info(f"saved resume bundle: {rp} (step {n})")


if __name__ == "__main__":
    main()
