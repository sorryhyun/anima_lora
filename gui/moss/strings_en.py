"""English strings for the MOSS-Image GUI; assembled in ``gui.moss.strings``."""

from __future__ import annotations

UI: dict[str, str] = {
    "window_title": "MOSS-Image LoRA",
    "model_missing": "Model not found: {path}\nRun `make download-model ARGS=moss-base` "
    "(ARGS=moss-sft for the SFT DiT), set Advanced → model_dir, or set "
    "ANIMA_MOSS_MODEL_DIR in .env. Files ComfyUI already has go in Advanced → "
    "dit / te_file / vae.",
    "scan_stale": "{stale} captions changed since their text cache — the next "
    "preprocessing run re-encodes them.",
    "scan_dupes": "{n} images share a file name with one in another subfolder — "
    "their cache files are prefixed with the folder name.",
    "tab_i2i_preprocess": "i2i Preprocess",
    "tab_i2i_train": "i2i Train",
    "i2i_task": "Task",
    "i2i_no_tasks": "No i2i task configs under configs/moss/i2i/.",
    "i2i_guide": "An i2i LoRA learns to turn a reference image into a target: the "
    "reference rides every forward as clean latent tokens. Stage builds the "
    "pairs, Preprocess caches each target with its reference (and caption), Train "
    "fits the LoRA, Test renders new references with it. Each form starts from "
    "configs/moss/i2i/<task>/; only your changes are saved.",
    "i2i_task_colorize": "colorize: B&W manga page → colour. Staging mangafies the "
    "colour corpus; the page is a full-size reference and the caption holds control "
    "items only, no OCR text (no vision tower). Test a manga page with the prompt "
    '"comic" (box-only text items and per-character colour items are optional), an '
    "illustration with its colour + series tags.",
    "i2i_task_sanitize": "sanitize: removes text and speech bubbles. Staging mines "
    "in-artist near-twin pairs (texted / clean); the texted page is a full-size "
    "reference. Test with the page's caption minus its text tags.",
    "i2i_stage_group": "1 · Stage",
    "i2i_stage_hint": "Builds the task's pair tree under post_image_dataset/i2i/ "
    "from the dataset (make i2i-stage TASK={task}; knobs in the [staging] table "
    "of i2i_tasks/configs/{task}.toml). EasyControl reads the same tree.",
    "run_stage": "Stage",
    "i2i_cache_group": "2 · Preprocess",
    "i2i_train_group": "3 · Train",
    "i2i_chain": "Stage, preprocess, then train",
    "i2i_test_group": "4 · Test",
    "i2i_test_hint": "Renders each reference with the LoRA, shown beside it. "
    "ref_image is one image or a folder of images; ref_scale and ref_vision must "
    "match the cache the LoRA trained on.",
    "i2i_staged": "{n} staged pairs.",
    "i2i_not_staged": "Not staged yet: {path} is missing. Run Stage first.",
    "i2i_stage_next": "Staging done — preprocessing.",
    "i2i_need_ref": "Set ref_image to an image or a folder of images.",
    "i2i_need_prompt": "With ref_vision off, the test needs a prompt: the page's "
    "caption.",
    "test_ref": "reference",
    "model_help_test": "The DiT to render with (base / sft) and how it runs. int8 "
    "(default): its block weights run as int8 on an fp32 stream, 7.8 GiB at 1024²; the "
    "Base file downloads on first use, sft rounds to nearest. It refuses loha and block "
    "swap. bf16: 10.7 GiB at 1024². Changing between them sets int8, stream and "
    "blocks_to_swap, which stay editable under Advanced.",
    "model_help_i2i": "The DiT to train (base / sft) and how it runs. bf16 (default "
    "here): this task's measured settings. int8: swap 36 at budget 0.07 with "
    "int8_save off, the plan the colorize config trains on; sanitize's largest sample "
    "peaks at 10.8 GB over six steps. It refuses loha. Changing between them sets int8, "
    "stream, block_dtype, ema_card, blocks_to_swap, swap_h2d_only, "
    "activation_memory_budget and int8_save, which stay "
    "editable under Advanced.",
    "model_help": "The DiT to train (base / sft) and how it runs. int8 (default): its "
    "block weights run as int8, about 1.1 s/step at a 13 GB peak, and 4.4 GiB of system "
    "memory stays pinned; the Base file downloads on first use, sft rounds to nearest. "
    "It refuses loha. bf16: about 1.6 s/step at the same peak with 36 blocks swapped, "
    "and it runs loha. Changing between them sets int8, stream, ema_card, "
    "blocks_to_swap, swap_h2d_only and activation_memory_budget, which stay editable "
    "under Advanced.",
    "recipe": "Recipe",
    "recipe_lora": "LoRA",
    "recipe_selective": "Selective",
    "recipe_selfdistill": "Self-distill",
    "recipe_help": "Loads a training config from configs/moss/: its values, and the default for every key another recipe sets. cache, output, model, trigger and the int8 / bf16 plan stay. LoRA: the plain recipe (lora.toml). Selective: a style preset; the LoRA on blocks 21-41 alone, more steps at high noise (sigma_mu -2.0), and each up started on the set's shared gradient directions (about 2 min of backward passes before step 1); 16 epochs. Self-distill: the flow loss on every step; at σ ≥ 0.95 a second term pulls toward Base's velocity with the training image in the text encoder, at the flow term's strength, on the samples where that teacher is closer to the target than the LoRA; 16 epochs, lr 1e-4. Its teacher embeds (image + caption through the TE, about a minute per 30 images) come from Preprocess with distill_teacher ticked; otherwise Train builds the missing or outdated ones first. Memorises less of the training compositions than plain LoRA, a little less style. docs/moss/experimental/self_distill.md.",
    "distill_teacher": "Self-distillation: caching the teacher embeds first (image + caption through the text encoder; only changed files re-encode).",
}
