# Baseline benchmark — gpt2 on cpu

num_prompts=8  output_len=32  max_batch_size=4

| System | Throughput (tok/s) | Wall-clock (s) | Peak GPU mem | Notes |
|--------|--------------------|----------------|--------------|-------|
| HF `generate()` — naive | 115.0 | 2.23 | n/a | |
| HF `generate()` — batched | 523.8 | 0.49 | n/a | |
| **mini-vLLM** | 116.8 | 2.19 | n/a | |
| vLLM (ceiling) | — | — | — | not available |
