"""Random @channel (caststation)-style prompts rendered on Anima.

Samples N tag prompts in the dataset's caption order (rating, count, character,
copyright, artist, general tags) from character / scene / pose pools modelled
on the caststation set, writes them as an ``inference.py --from_file`` list and
submits one render job to the daemon:

    Spectrum + ER-SDE + CNS (auto) + xattn boost 1.1 + DAVE (auto),
    30 steps, CFG 4, blocks compiled with a dynamic token axis.

    .venv/bin/python -m scripts.caststation_prompts --n 16
    .venv/bin/python -m scripts.caststation_prompts --n 8 --lora output/ckpt/cast.safetensors
    .venv/bin/python -m scripts.caststation_prompts --dry_run      # print prompts + argv only
"""

from __future__ import annotations

import argparse
import random
import time

from library.env import resolve_under_home
from scripts.tasks._common import INFERENCE_BASE, run_command
from scripts.tasks.inference import _spectrum_flags

ARTIST = "@sincos"
QUALITY = "masterpiece, best quality, score_7"
NEGATIVE = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"

# (count tag, [character + copyright tags], [look tags]) — the casts that recur in
# the set: Vocaloid / UTAU, Blue Archive Asuna, Needy Girl Overdose.
CASTS: list[tuple[str, list[str], list[str]]] = [
    (
        "1girl",
        ["hatsune miku", "vocaloid"],
        [
            "aqua eyes",
            "aqua hair",
            "twintails",
            "long hair",
            "grey shirt",
            "detached sleeves",
            "aqua necktie",
            "headset",
            "black skirt",
        ],
    ),
    (
        "1girl",
        ["kasane teto", "utau"],
        [
            "red eyes",
            "red hair",
            "twin drills",
            "drill hair",
            "grey shirt",
            "detached sleeves",
            "red necktie",
        ],
    ),
    (
        "1girl",
        ["akita neru", "vocaloid"],
        [
            "yellow eyes",
            "yellow hair",
            "side ponytail",
            "long hair",
            "grey shirt",
            "detached sleeves",
            "holding phone",
        ],
    ),
    (
        "1girl",
        ["kaai yuki", "vocaloid"],
        [
            "black hair",
            "low twintails",
            "hair bobbles",
            "hair ornament",
            "short hair",
            "red eyes",
            "blush stickers",
        ],
    ),
    (
        "1girl",
        ["otomachi una", "vocaloid"],
        [
            "blue eyes",
            "multicolored hair",
            "long hair",
            "hair ornament",
            "blush stickers",
        ],
    ),
    (
        "1girl",
        ["hatsune miku", "rabbit hole (vocaloid)", "vocaloid"],
        [
            "blue eyes",
            "blue hair",
            "gradient hair",
            "black hoodie",
            "hood",
            "fake animal ears",
            "rabbit ears",
            "fishnet thighhighs",
            "bandaid",
        ],
    ),
    (
        "1girl",
        ["asuna (blue archive)", "blue archive"],
        [
            "light brown hair",
            "long hair",
            "hair over one eye",
            "blue eyes",
            "halo",
            "large breasts",
            "grin",
            "mole under eye",
        ],
    ),
    (
        "1girl",
        ["chouzetsusaikawa tenshi-chan", "needy girl overdose"],
        [
            "blue eyes",
            "long hair",
            "gradient hair",
            "hair bow",
            "sailor collar",
            "star hair ornament",
        ],
    ),
    (
        "2girls",
        ["hatsune miku", "kasane teto", "mesmerizer (vocaloid)", "utau", "vocaloid"],
        [
            "blue hair",
            "red hair",
            "drill hair",
            "hat",
            "overalls",
            "collared shirt",
            "black necktie",
            "multiple girls",
        ],
    ),
    (
        "3girls",
        [
            "akita neru",
            "hatsune miku",
            "kasane teto",
            "triple baka (vocaloid)",
            "utau",
            "vocaloid",
        ],
        [
            "school uniform",
            "aqua hair",
            "red hair",
            "yellow hair",
            "twintails",
            "twin drills",
            "side ponytail",
            "multiple girls",
        ],
    ),
]

SCENES = [
    ["simple background", "white background"],
    ["simple background", "pink background"],
    ["indoors", "bedroom", "bed", "pillow"],
    ["indoors", "classroom", "desk", "chair"],
    ["outdoors", "rooftop", "fence", "sky"],
    ["outdoors", "night", "city lights", "street"],
    ["indoors", "convenience store", "shelf", "plastic bag"],
    ["indoors", "arcade", "crane game", "stuffed toy"],
    ["outdoors", "beach", "ocean", "blue sky"],
    ["gradient background", "light particles", "dark"],
]

POSES = [
    ["standing", "cowboy shot", "looking at viewer"],
    ["sitting", "knees up", "looking at viewer"],
    ["full body", "standing", "legs together"],
    ["upper body", "hand up", "v"],
    ["from above", "lying", "on back"],
    ["holding phone", "looking at phone", "upper body"],
    ["arms up", "stretching", "armpits"],
    ["squatting", "head rest", "looking at viewer"],
    ["leaning forward", "hands on own knees", "from below"],
]

EXPRESSIONS = [
    ["smile", "open mouth"],
    ["jitome", "closed mouth"],
    [":3", "blush"],
    ["grin", "sharp teeth"],
    ["expressionless"],
    ["sweatdrop", "flying sweatdrops"],
    ["smug", "half-closed eyes"],
    ["pout", "blush"],
    ["closed eyes", "happy"],
]

EXTRAS = [
    "emphasis lines",
    "heart",
    "musical note",
    "speech bubble",
    "english text",
    "sparkle",
    "motion lines",
    "character doll",
    "spoken heart",
    "drink",
    "holding microphone",
    "headphones",
    "nail polish",
    "choker",
    "bracelet",
]

# (width, height) on the 1024 tier, sides multiples of 16, ~4.1k tokens each:
# 16:9, 9:16, 4:3, 3:4.
SIZES = [(1360, 768), (768, 1360), (1184, 880), (880, 1184)]

# Spoken lines for the dialogue prompts, in the set's deadpan / snarky register.
# They ride the caption's OCR clause grammar: `Japanese text reads as "…".`
DIALOGUE_LINES = [
    "え、マジで留年？",
    "は？既読無視とかありえないんだけど",
    "もう帰っていい？",
    "ちょっと、見すぎ…",
    "今日もサボっちゃお",
    "それ、わたしのプリンなんだけど",
    "こいつ…",
    "ねむい…",
]
DIALOGUE_TAGS = ["speech bubble", "talking", "open mouth"]


def make_prompt(
    rng: random.Random, ratings: list[str], quality: bool, dialogue: bool = False
) -> str:
    count, names, look = rng.choice(CASTS)
    general = list(look)
    general += rng.choice(SCENES) + rng.choice(POSES) + rng.choice(EXPRESSIONS)
    general += rng.sample(EXTRAS, k=rng.randint(0, 2))
    if dialogue:
        general = [t for t in general if t != "english text"] + DIALOGUE_TAGS
    # Dedup, keep first occurrence; the general bag is unordered in the captions.
    general = list(dict.fromkeys(general))
    rng.shuffle(general)
    tags = [rng.choice(ratings), count, *names, ARTIST, *general]
    prompt = ", ".join(([QUALITY] if quality else []) + tags)
    if dialogue:
        prompt += f'. Japanese text reads as "{rng.choice(DIALOGUE_LINES)}".'
    return prompt


def _base_argv() -> list[str]:
    """inference.py + model paths from the shared ``make test`` base, minus the
    per-render knobs this script sets itself."""
    argv = list(INFERENCE_BASE[1:])  # drop the interpreter; run_command adds it
    drop = {
        "--prompt",
        "--negative_prompt",
        "--image_size",
        "--infer_steps",
        "--sampler",
        "--guidance_scale",
        "--seed",
        "--save_path",
        "--lora_multiplier",
    }
    out, i = [], 0
    while i < len(argv):
        tok = argv[i]
        if tok in drop:
            i += 3 if tok == "--image_size" else 2
            continue
        out.append(tok)
        i += 1
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=16, help="number of prompts / images")
    p.add_argument(
        "--dialogue",
        type=int,
        default=2,
        help="extra prompts where a character speaks a Japanese line",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="prompt-sampling seed; image seeds follow from it (default: time)",
    )
    p.add_argument(
        "--ratings",
        default="safe,sensitive",
        help="comma list of rating tags to draw from",
    )
    p.add_argument(
        "--no_quality",
        action="store_true",
        help="drop the 'masterpiece, best quality, score_7' prefix",
    )
    p.add_argument("--lora", nargs="*", default=[], help="LoRA file(s)")
    p.add_argument(
        "--lora_mult",
        nargs="*",
        type=float,
        default=None,
        help="multiplier per LoRA (default 1.0 each)",
    )
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--xattn_boost", type=float, default=1.1)
    p.add_argument(
        "--out",
        default=None,
        help="output dir (default output/tests/caststation/<stamp>)",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="print prompts and the inference argv, submit nothing",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--attach",
        action="store_true",
        help="stream the job's output instead of queueing detached",
    )
    mode.add_argument("--inline", action="store_true", help="bypass the daemon")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000
    rng = random.Random(seed)
    ratings = [r.strip() for r in args.ratings.split(",") if r.strip()]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = resolve_under_home(args.out or f"output/tests/caststation/{stamp}")
    out.mkdir(parents=True, exist_ok=True)

    lines = []
    for i in range(args.n + args.dialogue):
        w, h = rng.choice(SIZES)
        prompt = make_prompt(
            rng, ratings, quality=not args.no_quality, dialogue=i >= args.n
        )
        lines.append(f"{prompt} --w {w} --h {h} --d {seed + i}")
    prompt_file = out / "prompts.txt"
    prompt_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    argv = _base_argv() + [
        "--from_file",
        str(prompt_file),
        "--negative_prompt",
        NEGATIVE,
        "--save_path",
        str(out),
        "--infer_steps",
        str(args.steps),
        "--guidance_scale",
        str(args.cfg),
        "--sampler",
        "er_sde",
        "--cns",
        "auto",
        "--dave",
        "auto",
        "--xattn_boost",
        str(args.xattn_boost),
        *_spectrum_flags(stop_caching_step=args.steps - 1),
        "--compile_dynamic_seq",
    ]
    if args.lora:
        mults = args.lora_mult or [1.0] * len(args.lora)
        if len(mults) != len(args.lora):
            p.error("--lora_mult needs one value per --lora")
        argv += ["--lora_weight", *args.lora, "--lora_multiplier", *map(str, mults)]

    print(f"[caststation] prompt seed {seed}, {len(lines)} prompts -> {prompt_file}")
    for line in lines:
        print("  " + line)
    if args.dry_run:
        print("\n" + " ".join(argv))
        return
    run_mode = "inline" if args.inline else "attach" if args.attach else "detach"
    run_command("caststation", argv, mode=run_mode, stall_timeout=600)


if __name__ == "__main__":
    main()
