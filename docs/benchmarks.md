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
