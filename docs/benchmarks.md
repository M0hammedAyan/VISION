# Local model benchmark

## Qwen3.5 4B Q4_K_M

- Date: 2026-12-08
- Hardware: Windows 11 laptop, RTX 3050 6 GB VRAM, 16 GB RAM, Intel Core i5-13450HX
- Model: `qwen3.5:4b-q4_K_M`
- Command: `ollama run qwen3.5:4b-q4_K_M --think=false --verbose "Reply in one sentence of 25 to 35 words explaining why local models can help privacy."`
- Generated tokens: 31
- Generation time: 3.22 seconds
- Generation speed: **9.63 tokens/second**
- Prompt tokens: 33
- Prompt processing speed: 37.23 tokens/second
- Model load time: 15.35 seconds
- Total request time: 19.55 seconds

This is a single cold-start measurement. Only this model was running during the benchmark.

## Repeat measurement

- Date: 2026-12-08
- Model: `qwen3.5:4b-q4_K_M`
- Generated tokens: 28
- Generation time: 3.055 seconds
- Generation speed: **9.17 tokens/second**
- Prompt tokens: 33
- Prompt processing speed: 33.07 tokens/second
- Model load time: 21.525 seconds
- Total request time: 25.636 seconds

The earlier 9.63 tokens/second result was also valid for its run: 31 generated tokens over 3.22 seconds. Tokens/second is Ollama's `eval count / eval duration`; it varies between runs with cold-start load and generation duration. Both measurements used one model at a time.

## Qwen3.5 4B Q4_K_M with thinking disabled

- Date: 2026-12-08
- Model: `qwen3.5:4b-q4_K_M`
- LiteLLM/Ollama: LiteLLM `1.112.3` maps `reasoning_effort="none"` to Ollama `think=false`; Ollama `0.40.21`.
- Ollama options: `num_ctx=8192`, `num_predict=128`, `think=false`
- Prompt: the same 33-token privacy prompt used above
- Generated tokens per run: 21, 23, 32
- Generation times: 0.419, 0.456, 0.641 seconds
- Generation speeds: 50.18, 50.47, 49.90 tokens/second
- Median generation speed: **50.18 tokens/second**
- All three replies had visible content and no populated reasoning field.

These are three warm local API measurements using Ollama's `eval_count / eval_duration`; they exclude model loading and request overhead. This is not a controlled comparison with the earlier CLI measurements.
