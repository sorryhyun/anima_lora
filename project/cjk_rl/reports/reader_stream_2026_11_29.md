# The reader on its training stream (2026-11-29)

`rstream_1129_1340` (`probes/reader_stream.py`, forward and one backward a page).
Settings, question and gate are in the config header. Claude's read: closer, the key goes
into the run at scale.

## Facts

- The reader v8 was trained with `finetune_vl16_lora.py --stream fp32_lean`
  (`project/ocr_reader/core/vl16_stream.py`): the residual stream, the norms and the
  tower's embeddings in fp32 around bf16 GEMMs and bf16 attention cores. Its checkpoint
  holds bf16 values, and `anime_tools`' `OcrReader.load` runs it as an all-bf16 model, so
  every read and every loss backward of the line was on bf16. Only the reader's trainer
  and `project/ocr_reader/probes/precision_stream.py` installed the stream.
- `gd.Reader` takes `stream` now (`reader_stream` in a config of `s1.py` or `g1.py`): the
  same install on the loaded reader, for the read and the loss alike. It is refused
  beside `hayai_weight`: the install wraps transformers' `sdpa` and `flash_attention_2`
  for the process, and a fp32 query of another model would run on bf16.
- 96 saved string pages of `bscene_1129_1150` with a picked box, the string's
  cross-entropy on the reader's crop and its gradient at the crop's pixels, against the
  all-fp32 model (`sdpa`, TF32 off).
  `results/20261129-1333-reader_stream-rstream_1129_1340/` (local).

  | arm | gradient's relative distance, quartile cuts | mean | cosine, median / lowest | reads as fp32 reads | positions hit of 629 | s a page | peak GiB |
  |---|---|--:|---|--:|--:|--:|--:|
  | bf16 | 0.154 / 0.246 / 0.365 | 0.281 | 0.9706 / 0.626 | 87 of 96 | 185 | 0.076 | 2.47 |
  | bf16 again | 0.153 / 0.246 / 0.364 | 0.281 | 0.9706 / 0.626 | 87 of 96 | 185 | 0.076 | 2.47 |
  | `fp32_lean` | 0.070 / 0.116 / 0.181 | 0.139 | 0.9937 / 0.820 | 92 of 96 | 187 | 0.085 | 2.58 |
  | `fp32` (the full stream) | 0.071 / 0.116 / 0.180 | 0.139 | 0.9939 / 0.827 | 94 of 96 | 186 | 0.089 | 2.79 |

  The fp32 arm hit 186 positions. Bar: the two bf16 backwards against each other, 0.010
  at the median (0.009 / 0.010 / 0.012).
- On the reader's own val crops (`precl_vl16_ckpt_1127_1205`, `mainsub_1127_0706`'s best
  adapter, 32 crops): the gradient of the vision tokens leaving tower block 0 sat 0.41
  from fp32 on bf16 and 0.29 on `fp32_lean`, at the last block 0.088 and 0.034.
- `sents_1129_1330` under `--smoke` with `reader_stream = "fp32_lean"`: 24 groups through
  the end save and read, the 12 start pages' counts as on bf16, a group's loss 0.40 s
  against 0.31 s, peak 11.67 against 11.62 GiB
  (`results/20261129-1335-s1-smoke_sents_1129_1330/`, local).
- `configs/smoke_gate.toml` and `configs/sents_1129_1330.toml` hold the key.

## Interpretation

- On bf16 a page's gradient is a quarter of its norm away from the fp32 one at the
  median, twenty-odd times what a repeat moves it, and the lean stream halves that. The
  lean form gives what the full stream gives at less memory.
- The read moves on a few crops of a hundred and no count: the meter is the one the
  records were read on, at their precision.
- What is left on the stream (0.12) is the bf16 GEMMs and attention cores themselves.
  Nothing here says how much of either distance reaches a row's step after the DiT's
  two steps and the clip.
