# Community benchmark on NVIDIA GeForce GTX 1080 Ti

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce GTX 1080 Ti, 11 GiB VRAM
- CPU: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz (8 cores, 16 threads); installed RAM: 31.3 GiB; storage: sda     WDC WD5000LPCX-24C6HT0 sata; zram0; nvme0n1 GIGABYTE G440E1TB      nvme
- OS: Linux 6.12.118+deb13-amd64; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=300.00, power_draw_w=108.68, pcie=gen3 x16, pstate=P0, temp_c=58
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 73.1 (67.5-81.1) | 0.51 (0.49-0.60) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 897.6 (891.4-903.8) | not measured | 4.50 (4.47-4.54) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 854.6 (853.3-855.9) | not measured | 18.82 (18.79-18.84) |
| agent session, follow-up turns | 7406 (4997-9816) at the last turn | see below | up to 64 | 2 | see below | 75.0 (59.5-82.8) | 4.90 (2.29-5.47) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 34.2 % (11.1-57.2); earlier-turn tokens read again per session: 2 (1-3) (earlier turns that the cache did not hold; the 6788 (4439-9138) new tokens of the files are read once); first turn (nothing cached) first token: 16.67 s (1.14-32.20). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 498.4 | 1.135 | 66.0 |
| 1 | 4997 | 557 | 4440 | 845.1 | 5.414 | 82.7 |

### Skipped and failed

- failed agent: {'type': 'server_error', 'message': 'the GPU reported a fatal error and the engine ended: verify: layer 20 never rang (an illegal memory access was encountered); the next request restarts it'}
- failed agent: {'type': 'server_error', 'message': 'the GPU reported a fatal error and the engine ended: prefill copy_i32: an illegal memory access was encountered; the next request restarts it'}

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 121 s.
