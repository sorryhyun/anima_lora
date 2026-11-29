# DRaFT-emb — glyph rows taught on the 4-step student, used on the base

A note on the method the line runs on: what it is, why it has this shape, what has been
measured, the conditions it seems to need, what is still open (two open points and
Claude's questions), and where it sits in the literature. How a run goes in detail is in [README.md](README.md); the runs are in
[reports/README.md](reports/README.md), what comes next in [plan.md](plan.md). What the
sentence stage adds on top (a loss a glyph, the second step, the layout bank) is in
[draft_emb_sent.md](draft_emb_sent.md).

Written 2026-11-25, brought up to the sentence stage 11-26, rearranged on the user's method
figure 11-29. The name is the user's (11-29): DRaFT for the backward, emb for what is
trained. The note was `turbo_refl.md` (Turbo ReFL) before.

## The method

Reward backpropagation through the last sampling step only (the DRaFT-1 / ReFL shape), into
token embeddings as textual inversion trains them, with an OCR reader's loss as the reward.
The images come from the distilled 4-step student, and the trained rows are used on the base
model.

```
training   e[g] ─► student: steps 1 – 3 (no graph) ─► step 4 (graph) ─► pixel head ─► crop ─► reader ─► L
            ▲                                         σ 0.5 → 0                                       │
            └──────────── ∂L/∂e[g]: back through the reader, the pixel head and step 4 ◄──────────────┘

inference  e[g] ─► base model at its ordinary sampler (N steps, σ 1 → 0) ─► decoder ─► page
```

`e[g]` is glyph g's row of the embedding table. Everything else in the picture is frozen:
the other rows, the denoiser, the decoder, the detector and the reader.

Three choices make it this method and not plain reward fine-tuning:

- The image comes from the distilled few-step student (the 4-step turbo), not from the base
  model. The early steps run with no graph; only the last one or two are differentiated. The
  glyph stage differentiates the last step (DRaFT-1), the sentence stage the last two.
- What is trained sits on the text side: one row of the embedding table a glyph.
- The reward is a small OCR reader's cross-entropy of the asked glyph on the crop where the
  glyph was drawn, and it is differentiated, not sampled as a score.

### The four σ bands

With shift 3 the student's steps sit at σ 1 → 0.9 → 0.75 → 0.5 → 0, so the last step alone
is the second half of the trajectory and its output is the image itself.

| step | σ | the student draws | graph | a row learns | steps of a 30-step sampler in the band |
|---|---|---|---|---|---|
| 1 | 1 → 0.9 | layout | none | – | 8 |
| 2 | 0.9 → 0.75 | coarse shapes | none | – | 7 |
| 3 | 0.75 → 0.5 | glyph position | sentence stage only | sentence stage: its glyph on its window | 8 |
| 4 | 0.5 → 0 | strokes, the final image | kept | its glyph, by the reader's cross-entropy | 7 |

The "draws" labels are the figure's. What backs them is under "What has been measured" (the
text swap and the layout hold); steps 1 and 2 have not been read apart. The last column is
arithmetic on a 30-step sampler at the same shift, for scale: its last step, the one DRaFT-1
would differentiate there, covers σ 0.09 → 0.

### The reward

```
L = CE(g | crop)                 a page with a box
L = −log(top text score)         a page with no box (the text detector's score)
```

g is the asked glyph and the loss sees only its crop. In a string, each glyph is read on the
window its quote token's cross-attention points at, and only its own row takes that
gradient. A second reader's term ran beside this one up to 11-26 and is off (README, Rules).

### What one step and one row avoid

| route | what goes wrong | here |
|---|---|---|
| backprop through every sampling step | gradients explode (DRaFT) | one differentiated step, two in the sentence stage |
| a reward on free denoiser weights | collapse toward one high-reward image | only rows move |
| policy-gradient RL (DDPO, DPOK, Flow-GRPO) | one scalar an image, many samples | a dense gradient on the crop |

Denoiser calls a training render, the base taken at 30 steps:

| | calls | with a graph |
|---|---|---|
| full-chain DRaFT on the base | 30 | 30 |
| DRaFT-1 on the base | 30 | 1 |
| this method, on the student | 4 | 1 (2 in the sentence stage) |

The first two rows of the routes table are the literature's findings and were not run here.
The third has a run of this line behind it (the GRPO stage, below).

### Knowledge moves the other way

In distillation the base is the teacher and its targets go into the student's weights. Here
the student is a cheap differentiable stand-in for the base, and what its gradient teaches
lands in an input both models read: the student and the base share the embedding table, so
a row taught on the student is used on the base at its ordinary sampler, with no adapter.

## What has been measured

Facts, each from the named report. Every run is in [reports/README.md](reports/README.md);
the sentence stage's are in [draft_emb_sent.md](draft_emb_sent.md).

- 16 rows trained this way read alone on 59 of 256 held-out pages before, and on 136, 175
  and 199 after 8, 16 and 24 steps a row ([g1long](archive/reports/g1long_2026_11_25.md)).
- The same reader used as a scalar reward under GRPO, on sentence captions with every row
  trainable, changed nothing on the ruler in 300 groups ([p1](archive/reports/p1_2026_11_13.md)).
  The two setups differ in more than the gradient.
- A trained row keeps its length and its neighbours in the table and turns about 15°. Part of
  the turn is common to all rows: the other rows' mean displacement alone takes a row that
  spent no render from 59 to 112, where a drawn direction of the same length stays at 59
  ([row_line](archive/reports/row_line_2026_11_25.md)). That displacement, measured on 8 hiragana
  and 8 kanji, takes the 164 kana rows from 743 to 1 322 of 2 624 pages before any of them is
  trained, and 6 steps a row take them to 1 785 ([g2a](archive/reports/g2a_2026_11_25.md)); from
  jp_v1's rows with no shared start, 16 guarded steps take them to 1 716
  ([g2b](archive/reports/g2b_2026_11_26.md)).
- A row that already reads can be pushed past its glyph by further steps (あ to あら,
  [g1shared](archive/reports/g1shared_2026_11_25.md)).
- Rows trained one glyph a caption carry into short kana strings: the whole string alone
  19 → 52 of 96 pages at 2 glyphs, 0 → 0 at 5 – 8
  ([sent_prep](reports/sent_prep_2026_11_26.md)).
- With a render's text swapped at a step, a page follows the text of the last two steps and
  mostly keeps the earlier text when only the last step's is swapped (the same report).
- A page's bubble is set before σ 0.75: with the text swapped for the last two steps the
  bubble's median IoU is 0.97 to the first text's page and 0.64 – 0.68 to the second's; two
  own pages' picked boxes have their centres within 0.1 of the side on 0.80 – 0.83 of the
  pairs at one (scene, seed) and on 0.18 – 0.20 at another seed
  ([layout_hold](reports/layout_hold_2026_11_27.md)).
- On the base model (anima-base-v1.0, 28 steps, cfg 4, VAE decode, a sign prompt the rows
  never saw) the 24-step rows of 4 glyphs letter one clean glyph on all 8 renders, by
  Claude's labelled read, where the start rows repeat the glyph or add others
  ([g1long](archive/reports/g1long_2026_11_25.md), second part). Eight renders; model, sampler,
  decoder, frame and size all differ from training at once.
- Cost on a 16 GB card: about 3 s for a group of 4 renders with their backward passes.

## Conditions it seems to rest on

The four are the user's (2026-11-25), under the figure's headings. The notes under each are
how the glyph stage meets it.

1. The glyph is already in range. The task is built from data the model has already
   learned: the scenes are training captions, and the rows were first seeded by ordinary
   training, so the model already draws the glyph on some renders. The reward selects and
   sharpens something inside the model's range. A single differentiated step has no
   direction toward a thing the frozen denoiser cannot draw at all.
2. A small, exact reader. It has to be right on a lone glyph, calibrated enough that a
   confidence floor separates a drawn glyph from noise, and small enough to run and
   differentiate once per render. Its blind spots become the method's: it cannot tell a small
   kana from the full-size one drawn alone, or ニ from 二.
3. A small trained region. One row a glyph, a fixed short step, everything else frozen. A
   row can change what its token asks for and nothing about how the model draws, which
   bounds how far the reward can be gamed and is also why the result moves to the base
   model.
4. A clear place to draw. The caption fixes a scene and a speech bubble and asks for the
   glyph in it; the loss is taken on the detected crop only, and the rest of the page is
   asked for nothing.

## Open points

Two of Claude's notes, kept on the user's call (2026-11-29). Neither is measured.

- Reader-shaped lettering. The part of a row's move that all rows share may be a drift
  toward what the reader finds easiest: the trained rows' signs are bold, clean and centred.
  For dialogue that is the aim. For SFX and hand-lettered text a reader-shaped style would be
  a loss, and nothing here measures the variety of lettering before and after.
- Dependence on the prompt. A row trained to letter itself in a tagless caption may letter
  less inside dialogue, with `speech bubble, japanese text` back around a sentence. The
  ruler-frame read planned for it has not run (plan.md, before the v2 preview).

## Questions (Claude's)

Doubts about the method, none of them measured unless a report is named. Each ends with the
check that would answer it.

1. Is the student a stand-in row by row? The transfer rests on 8 base renders of 4 glyphs.
   The student differs from the base by a merge and the turbo delta, and three things change
   at once on the way to the base: 4 steps become 28, cfg 1 becomes 4, the pixel head becomes
   the VAE. A row sits in the conditional branch only, so cfg 4 multiplies what the row
   changes, and a row that just reads at cfg 1 may already be past its glyph (あ to あら) on
   the base. Check: the kana rows at 0, 4, 6 and 16 steps read on the base
   (`probes/base_sign.py`), and whether the step count that reads best on the student is the
   one that reads best on the base.
2. How much of the gain is the glyph's? The shared displacement takes the kana from 743 to
   1 322 before a row is trained and the rows' own steps from 1 322 to 1 785
   ([g2a](archive/reports/g2a_2026_11_25.md)), so more than half of the gain belongs to no
   glyph. Check: the permuted-label control (plan.md, not run), and, of the pages that went
   from no read to a read, how many showed a wrong glyph before and how many showed no text.
   If nearly all showed no text, the rows teach the model to letter more than what to
   letter, and one shared vector would carry most of it.
3. What does a trained row do in the steps it was not trained through? The gradient is taken
   with x at σ 0.5 held fixed, but the row conditions all four steps of the next render and
   every step on the base. What it changes there (how many bubbles, how large the text,
   repeats) is neither rewarded nor penalised, and the letters read beyond the glyph
   (`extra`) may come from it. Check: on the student, the trained row at the last step only
   against at all four, a swap of the rows at a step as `probes/text_swap.py` swaps the
   text. The difference in `solo` and in `extra` is the early steps' share.
4. Does a row that is out of range walk at random? A row moves 0.03 row norms a step
   whatever the gradient's size. The guards stop a row that reads; nothing slows a row whose
   renders do not agree, and g2a's report sorts 17 of 164 rows as not learned. Check: per
   row, the agreement of its 16 render gradients against its gain. If the rows not learned
   are the ones with no agreement, agreement is condition 1 measured a row, and the step
   could be scaled by it.
5. The rows that need the method most may be the ones it cannot reach. Condition 1 asks that
   the model already draws the glyph on some renders; on the scene pool's grid a kanji read
   alone at 0.05 against a hiragana's 0.27
   ([glyph_scenes](archive/reports/glyph_scenes_2026_11_25.md)). Check: the kanji one by one
   on the start rows, and the share at zero. That share needs a change in the denoiser,
   where condition 3 no longer protects.
6. Do the rows hold under what a user stacks on the base? The pack is used with style LoRAs
   and with the turbo LoRA; the transfer read is the bare base. Check: the base read of
   question 1 once more with a style LoRA loaded.

## Related work

| method | trained | images from | gradient through | signal | used on |
|---|---|---|---|---|---|
| DRaFT-1 (Clark et al., ICLR 2024) | denoiser LoRA | same model, full sampler | last sampling step only | differentiable reward model | same model |
| ReFL / ImageReward (Xu et al., NeurIPS 2023) | denoiser weights | same model, random late step | one step to x̂₀ | ImageReward score | same model |
| ReNO (Eyring et al., NeurIPS 2024) | initial noise, per prompt | one-step distilled model | one-step generator, decoder | preference reward ensemble | same one-step model |
| DPO-Diff (Wang et al., ICML 2024) | discrete prompt words | same model | few steps only (shortcut text gradient) | differentiable image loss | same model |
| Textual inversion (Gal et al., ICLR 2023) | one token embedding | noised reference images | denoising loss | reconstruction | same model |
| TextCraftor (Li et al., CVPR 2024) | text encoder weights | same model | denoiser to x̂₀, decoder | aesthetic and CLIP rewards | same model; stacks with UNet fine-tunes |
| AnyText (Tuo et al., ICLR 2024) | text control modules | training images | one step to x̂₀, OCR | text perceptual loss (OCR features) | same model |
| Flow-GRPO (Liu et al., NeurIPS 2025) | denoiser LoRA | same model, fewer SDE steps | none (policy gradient) | OCR accuracy, GenEval, PickScore | same model |
| this method | one embedding row a glyph | distilled 4-step student | last step, decoder, OCR | OCR cross-entropy on the crop | the base model |

Also near: AlignProp (reward backpropagation into a denoiser LoRA), DDPO and DPOK (policy
gradient), Glyph-ByT5 (glyph knowledge placed in the text encoder).

The closest are ReNO, which uses a one-step model as a cheap differentiable stand-in, and
DPO-Diff, which sends a short gradient into the prompt. Neither carries what it learns to a
different model; that transfer is the claim to test.

The table is the method figure's. Its entries were not re-read from the papers' PDFs for
this note.
