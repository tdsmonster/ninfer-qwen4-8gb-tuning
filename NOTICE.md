# NOTICE

This repository is an independent, unofficial tuning record. It is not affiliated
with the NInfer-all authors or the Qwen team.

Third-party components referenced (not redistributed here):

- **NInfer-all** — engine used for all measurements.
  Apache License 2.0. https://github.com/iamwavecut/ninfer-all
  (binaries are downloaded separately from its releases page)

- **Qwen4-35B-A3B** — model weights and quantized `.ninfer` artifacts, published
  by the Qwen team and community quantizers (e.g. WaveCut) on Hugging Face.
  Their own licenses apply. No model files are included in this repository.

- **Benchmark haystack text** — `tools/prompts_long/*.txt` and
  `tools/longctx/base/p120k.txt` are excerpts/concatenations of English
  Wikipedia articles (CC BY-SA 4.0), used only as benchmark prompts.
  The needle facts and codes in `tools/longctx/gen_prompts.py` are synthetic.

Everything else (docs, configs, scripts) is MIT-licensed; see LICENSE.
