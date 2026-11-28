# The layout bank's screen (2026-11-28)

`lscreen_1128_1206` (`probes/layout_screen.py`, forward only): step 1 of
[idea.md](../idea.md). Its settings, question and gate are in its config header. The read is
Claude's on the counts; no page was viewed. The micro arm it leads to is planned and not
queued (the user, 11-28: "마이크로 arm은 일단 plan으로만 달아놓자").

## Facts

- 2 048 pages, 18.0 min: the 16 training scenes at seeds 5000 – 5015 (256 cells), each cell
  rendering the same eight strings of 5 – 8 glyphs on kmix's rows. Set A (`いやおまえさ`,
  `いちにーさん`, `こ…これは!!?`, `キメキメッ`) picks, set B (`これは……!!`, `わかるかね!!`,
  `おいしいっ`, `バルゼリオーン!`) checks. Read by v8_preview, the key with the look-alike
  fold. 71 pages have no box. `results/20261128-1225-layout_screen-lscreen_1128_1206/`,
  pages and `cells.json` under `output/cjk_rl/layout_screen/lscreen_1128_1206/` (local).
- A cell's count is the positions its picked box's read hits over the positions asked. A
  cell's A share runs from 0 to 0.76, its B share from 0 to 0.81. By string, over all cells:
  0.299, 0.370, 0.401, 0.441 (A) and 0.696, 0.465, 0.445, 0.285 (B).
- A against B over the 256 cells correlates at 0.668; with each scene's mean taken out,
  0.464. B against the cell's median picked-box area: 0.359.
- B share by quartile of the A share (64 cells each): 0.311, 0.434, 0.492, 0.599.
- The lists in `cells.json`, 64 cells each, four a scene: `bank` is a scene's four cells of
  the highest A share, `control` four drawn at random from the scene's 16. 18 cells are in
  both. Spread unknown beyond the control.

  | cells | n | A share | B share |
  |---|--:|--:|--:|
  | all | 256 | 0.377 | 0.459 |
  | bank | 64 | 0.528 | 0.520 |
  | control | 64 | 0.381 | 0.451 |
  | the 64 of the highest A share, scenes not held even | 64 | 0.574 | 0.598 |

- By scene, the bank's B share minus the scene's: 0.061 ± 0.011 over the 16 scenes, over 0
  in 15 (scene 87 under). A scene's B share over its 16 cells runs from 0.236 (scene 78) to
  0.618 (scene 117).
- The 64 cells of the highest A share with scenes not held even come from 15 scenes, 11
  each from scenes 24 and 117.
- Glyphs drawn over asked: the bank 0.99, all cells 0.85. Pages whose picked box stands
  tall: the bank 0.350, all cells 0.320.
- SAM3's box of the bubble is not in this screen; the pages are kept.

## Interpretation

- A cell's read of long strings is its own on strings it was not picked on, inside a scene
  as well: the header's first branch, so the micro arm on `bank` against `control` is what
  follows.
- The scene carries as much as the seed. Held to four cells a scene, the bank reads the
  check strings 0.06 over all cells; picked across scenes it reads 0.14 over, by leaning on
  two scenes. The even pick keeps the two arms on the same scenes, at the price of a smaller
  gap between them.
- The bank's pages draw about as many glyphs as were asked where the average cell draws
  0.85: what the screen picks is room. It does not pick for standing tall.
- The gap the micro arm has to show itself through is 0.52 against 0.45 of positions on the
  training pages; whether that reaches pages nobody screened is what the arm measures.
