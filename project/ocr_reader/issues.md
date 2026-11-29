# Issues — the OCR reader line

Things found that are not fixed and not yet an item of a plan. One entry each: what was
seen, where it was counted, what it touches. An entry leaves this file when a plan takes it
up or it is fixed.

## The reader is trained on the fp32 stream and read on bf16 (2026-11-29)

- v8 was trained with `finetune_vl16_lora.py --stream fp32_lean` (`core/vl16_stream.py`,
  the default from 11-27), and the trainer's own val runs on that stream. Every read
  outside the trainer is all-bf16: `anime_tools`' `OcrReader.load` (0.18.1) and
  `core/readers.py`'s `Vl16Reader` load `dtype=torch.bfloat16` and install nothing. The
  eval numbers on record for v8 are bf16 reads.
- Counted on the cjk_rl line (`rstream_1129_1340`, 96 generated pages' crops, against
  the all-fp32 model;
  [reader_stream](../cjk_rl/reports/reader_stream_2026_11_29.md)): the read is fp32's on
  87 crops on bf16 and on 92 on `fp32_lean`, the two differ on 9, positions hit 185 and
  187 of 629. The loss gradient at the pixels sits 0.246 from fp32's on bf16 and 0.116 on
  the stream, so cjk_rl runs its reader on the stream from that day (`gd.Reader`'s
  `stream`, importing `vl16_stream` from this folder). The pages are generated lettering,
  not the reader's data; no labelled set has been read both ways.
- On the reader's val crops (`precl_vl16_ckpt_1127_1205`, `mainsub_1127_0706`'s best
  adapter): teacher-forced top-1 agrees with fp32 at 0.9929 on bf16 and 0.9965 on
  `fp32_lean`. About a tenth slower a crop and 0.1 GiB more.
- What a move to the package needs: `vl16_stream.install` registers its attention
  wrapper on transformers' `sdpa` and `flash_attention_2` for the whole process and
  casts any fp32 query to bf16, and a stage process holds the tagger and SAM3 beside the
  reader, so the cast has to live inside the reader.
- Proposed, not taken up (the user, 11-29: "이 항목을 ocr reader project의 issues.md 에
  넣자"): `OcrReader.load(stream="fp32_lean")` as an option with bf16 the default, which
  cjk_rl then takes from the package; the eval sets (Manga109, doujin, K3) read on both,
  and the default moves only if the stream reads level or better.

## The tower adapter's delta is rounded into bf16 at load (2026-11-29)

- The files: the base and `lm.safetensors` are bf16, `adapter_model.safetensors` (the
  tower LoRA) is fp32. `OcrReader.load` and `Vl16Reader` merge it into the bf16 base
  (`merge_and_unload`), so each merged weight is `W + ΔW` rounded to bf16. In training
  on the stream the adapter's output was added to the fp32 stream beside the bf16 GEMM,
  unrounded.
- Not counted: how much of ΔW the rounding keeps, and whether a read moves. An arm of the
  eval above could hold it (the adapter left unmerged, or the tower's adapted linears
  kept fp32).
