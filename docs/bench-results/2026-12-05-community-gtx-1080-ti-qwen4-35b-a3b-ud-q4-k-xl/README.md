# Community benchmark on NVIDIA GeForce GTX 1080 Ti

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce GTX 1080 Ti, 11 GiB VRAM
- CPU: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz (8 cores, 16 threads); installed RAM: 31.3 GiB; storage: sda     WDC WD5000LPCX-24C6HT0 sata; zram0; nvme0n1 GIGABYTE G440E1TB      nvme
- OS: Linux 6.12.118+deb13-amd64; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=300.00, power_draw_w=99.66, pcie=gen3 x16, pstate=P0, temp_c=57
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 37.2 (31.8-44.2) | 0.97 (0.81-1.13) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 704.0 (678.3-729.6) | not measured | 5.75 (5.54-5.96) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 724.9 (721.3-728.4) | not measured | 22.21 (22.12-22.30) |
| agent session, follow-up turns | 14909 (14906-14912) at the last turn | see below | up to 64 | 2 | see below | 47.5 (24.3-53.6) | 5.70 (3.89-8.98) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14131) new tokens of the files are read once); first turn (nothing cached) first token: 4.72 s (3.76-5.69). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 147.7 | 3.757 | 38.7 |
| 1 | 4999 | 559 | 4440 | 685.7 | 6.568 | 39.0 |
| 2 | 6524 | 5054 | 1470 | 341.4 | 4.36 | 41.0 |
| 3 | 9813 | 6582 | 3231 | 361.5 | 8.98 | 24.3 |
| 4 | 11934 | 9866 | 2068 | 370.7 | 5.868 | 29.4 |
| 5 | 14906 | 11980 | 2926 | 453.8 | 6.55 | 49.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 176 s.
