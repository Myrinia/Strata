# Community benchmark on NVIDIA GeForce GTX 1080 Ti

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce GTX 1080 Ti, 11 GiB VRAM
- CPU: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz (8 cores, 16 threads); installed RAM: 31.3 GiB; storage: sda     WDC WD5000LPCX-24C6HT0 sata; zram0; nvme0n1 GIGABYTE G440E1TB      nvme
- OS: Linux 6.12.118+deb13-amd64; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=300.00, power_draw_w=90.35, pcie=gen3 x16, pstate=P0, temp_c=51
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 5 | not measured | 56.1 (48.2-58.6) | 0.51 (0.50-57.25) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 849.0 (842.1-855.9) | not measured | 4.76 (4.72-4.80) |
| 16K prompt, fresh | not measured | not measured | 24 cap | 0 | not measured | not measured | not measured |
| agent session, follow-up turns | not measured at the last turn | see below | up to 64 | 0 | see below | not measured | not measured |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: not measured; earlier-turn tokens read again per session: 0 (0-0) (earlier turns that the cache did not hold; the 0 (0-0) new tokens of the files are read once); first turn (nothing cached) first token: not measured. Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |

### Skipped and failed

- failed chat: {'type': 'server_error', 'message': 'the GPU reported a fatal error and the engine ended: verify: layer 32 never rang (an illegal memory access was encountered); the next request restarts it'}
- failed 16K: {'type': 'server_error', 'message': 'the GPU reported a fatal error and the engine ended: prefill copy_i32: an illegal memory access was encountered; the next request restarts it'}
- failed 16K: {'type': 'server_error', 'message': 'the GPU reported a fatal error and the engine ended: prefill copy_i32: an illegal memory access was encountered; the next request restarts it'}
- failed agent: HTTP 503: b'{"error": {"type": "server_error", "message": "the GPU reported a fatal error 3 times in 10 minutes, so the engine is not started again (the last: fatal GPU error: prefill copy_i32: an illegal memory '
- failed agent: HTTP 503: b'{"error": {"type": "server_error", "message": "the GPU reported a fatal error 3 times in 10 minutes, so the engine is not started again (the last: fatal GPU error: prefill copy_i32: an illegal memory '

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 175 s.
