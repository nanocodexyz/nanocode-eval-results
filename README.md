# nanocode-eval-results

Raw per-trial evaluation outcomes and a standalone recomputation script (`verify.py`) for the Terminal-Bench 4.1 62-task CPU subset results reported in the Nanocode 1.0 blog post.

Every pass rate, trial count, error count, and cost per pass in the 10-pair table is recomputed directly from the published trial records in `data/` (`verify.py` verifies internal consistency against `data/blog_table.json`; `scripts/plot_tb41.py` generates the chart with 20,000-resample task-clustered 95% bootstrap CIs).

## Quick verification

Requires Python 3.9+ (standard library only, no third-party packages):

```bash
python3 verify.py
```

For machine-readable output:

```bash
python3 verify.py --json
```

## Verified results (Terminal-Bench 4.1 CPU — 62 tasks × 5 repeats = 310 trials)

| Harness | Model | Pass rate (310 trials) | Errored | Spend (USD) | Cost / pass | Source |
|---|---|---:|---:|---:|---:|---|
| Nanocode (`nc-codex`) | GPT-6.2 Astra | 68.4% (212/310) | 4 | $1,462.99 | $6.90 | Single `nanoeval` run (`3ae21058`) |
| Pi 1.8 | GPT-6.2 Astra | 68.4% (212/310, 5 infra-retry runs) | 0 | $1,290.23 | $6.09 | 6 stitched `nanoeval` runs (`1cb0d57b`–`2c228d21`) |
| Codex | GPT-6.2 Astra | 62.6% (194/310) | 0 | $1,409.14* | $6.87* | Harbor Hub (`2ee86a5a`, 62 CPU subset) |
| Nanocode (`nc-codex`) | GPT-6.2 Sol | 64.5% (200/310) | 1 | $331.88 | $1.66 | Single `nanoeval` run (`731a3429`) |
| Pi 1.8 | GPT-6.2 Sol | 63.2% (196/310) | 0 | $355.75 | $1.82 | 6 stitched `nanoeval` runs (`1cb0d57b`–`2c228d21`) |
| Codex | GPT-6.2 Sol | 62.9% (195/310) | 0 | $349.16* | $1.72* | Harbor Hub (`ecdbb97b`, 62 CPU subset) |
| Nanocode (`nc-claude`) | Claude Opus 5.5 | 68.1% (211/310) | 5 | $4,177.94 | $19.80 | Single `nanoeval` run (`07d0ed92`) |
| Claude Code | Claude Opus 5.5 | 65.2% (202/310) | 0 | $4,718.65* | $21.74* | Harbor Hub (`24f711aa`, 62 CPU subset) |
| Claude Code | Claude Fable 5.2 | 64.2% (199/310) | 0 | $16,492.76* | $76.00* | Harbor Hub (`a8c62ada`, 62 CPU subset) |
| Claude Code | Claude Sonnet 5.5 | 62.6% (194/310) | 0 | $7,333.64* | $34.76* | Harbor Hub (`cf669033`, 62 CPU subset) |

\* Harbor Hub publishes aggregate spend at the 66-task leaderboard-row level rather than per trial; Harbor cost/pass is `total_cost_usd / successes` over the full 66-task Harbor row, while Harbor pass rates are computed strictly over the exact 62 CPU tasks (310 trials). See [Methodology](#methodology) below.

## Benchmark & task set

- **Benchmark:** Terminal-Bench 4.1.0 (Harbor dataset version `753d0cbf-a35c-4f27-8f78-c25a843f1c69`, leaderboard `947c0b13-1d0f-43e0-bd7b-7e5d8c16187a`).
- **CPU subset (`terminal-bench-4.1-cpu`):** 62 tasks × 5 repeats = 310 trials per harness/model pair (nanoeval digest `6ebdcaf5f0cb8861e27cc2a04e844f32538c0b4e8a541bb91e45159f6db28edb`).
- **Excluded non-CPU tasks (4 of 66):** `fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`, and `medical-claims-processing`.
- All 62 CPU task names and SHA-256 task content hashes are pinned in [`data/tasks.json`](data/tasks.json).

## Exact harness & model versions

| Pair | Harness & version | Model & thinking effort | Run / Row IDs |
|---|---|---|---|
| Nanocode + GPT-6.2 Astra | `nanocode-ts build-18a755f` / `nanocode-cli-1a946f3` (`codex` adapter) | `gpt-6.2-astra` (`max`) | `3ae21058-9ad3-4341-9fa8-9f337d043201` |
| Nanocode + GPT-6.2 Sol | `nanocode-ts build-18a755f` / `nanocode-cli-1a946f3` (`codex` adapter) | `gpt-6.2-sol` (`max`) | `731a3429-a801-40b2-a58e-f43eef03e94c` |
| Nanocode + Claude Opus 5.5 | `nanocode-ts build-e2c39f6` / `nanocode-cli-37fc0e8` (`claude` adapter) | `claude-opus-5-5` (`max`) | `07d0ed92-a234-41c9-9d90-b7f6c97a4975` |
| Pi 1.8 + GPT-6.2 Astra | `badlogic/pi-mono v1.8.0` (`responses` API via `nanoeval`) | `gpt-6.2-astra` (`max`) | `1cb0d57b`, `67eeb7de`, `050d1281`, `5641c7c4`, `1d584e30`, `2c228d21` |
| Pi 1.8 + GPT-6.2 Sol | `badlogic/pi-mono v1.8.0` (`responses` API via `nanoeval`) | `gpt-6.2-sol` (`max`) | `1cb0d57b`, `67eeb7de`, `050d1281`, `5641c7c4`, `1d584e30`, `2c228d21` |
| Codex + GPT-6.2 Astra | `codex 0.169.0` (Harbor Hub) | `GPT-6.2 Astra` (`max`) | `2ee86a5a-01da-47d9-8d54-4e2a6829915a` |
| Codex + GPT-6.2 Sol | `codex 0.169.0` (Harbor Hub) | `GPT-6.2 Sol` (`max`) | `ecdbb97b-0d45-46b9-846c-59abf8d902a5` |
| Claude Code + Claude Opus 5.5 | `claude-code 2.1.284` (Harbor Hub) | `Opus 5.5` (`max`) | `24f711aa-b0cc-4f09-8627-b5f70a27b73b` |
| Claude Code + Claude Fable 5.2 | `claude-code 2.1.321` (Harbor Hub) | `Fable 5.2` (`max`) | `a8c62ada-1715-4553-bd4b-87cbf2527290` |
| Claude Code + Claude Sonnet 5.5 | `claude-code 2.1.284` (Harbor Hub) | `Sonnet 5.5` (`max`) | `cf669033-4634-484b-ba50-b6b09963231e` |

## Methodology

1. **Every attempted trial counts in the denominator (`passed / 310`).** Infrastructure errors, runner lease expirations, timeouts, and unfinished rows are kept in the 310-trial denominator as non-passes and are never dropped.
   - Nanocode + GPT-6.2 Astra (`3ae21058`): 212 passed, 94 failed, 4 errored (310 total).
   - Nanocode + GPT-6.2 Sol (`731a3429`): 200 passed, 109 failed, 1 errored (310 total).
   - Nanocode + Claude Opus 5.5 (`07d0ed92`): 211 passed, 94 failed, 5 unfinished/errored (310 total).
2. **Pi 1.8 stitching (1 initial + 5 infra-retry runs).** The initial Pi 1.8 run (`1cb0d57b`) hit `nanoeval` infrastructure errors (container proxy overload and a sandbox `slot.sh` unbound-variable bug, since fixed); five follow-up runs (`67eeb7de`, `050d1281`, `5641c7c4`, `1d584e30` [Sol-only], `2c228d21`) retried infra-errored slots (first-attempt-only pass rate in `1cb0d57b` before infra retries was 34.2% Astra / 36.1% Sol). All 1,301 raw attempts across all 6 runs are preserved unmodified under `data/nanoeval/runs/`. Stitching selects the latest settled (`passed` or `failed`) attempt for each `(task, repeat)` slot across the 6 runs (yielding 310/310 settled trials with 0 errors for both Astra and Sol). Cost/pass in the blog table sums list-priced token spend across the 310 stitched settled trials ($1,290.23 / 212 = $6.09/pass for Astra; $355.75 / 196 = $1.82/pass for Sol). Running `python3 verify.py --json` also reports the total spend across all 6 raw runs including retried errored attempts ($1,525.49 / 212 = $7.20/pass for Astra; $426.86 / 196 = $2.18/pass for Sol).
3. **Token pricing & cost per pass.**
   - **OpenAI (`nanoeval` runs):** Recomputed directly from per-trial `input_tokens`, `cached_tokens`, and `output_tokens` using official list pricing in [`data/pricing.json`](data/pricing.json) (`gpt-6.2-astra`: $8.00 / $0.40 / $40.00 per 1M uncached input / cached input / output; `gpt-6.2-sol`: $2.00 / $0.10 / $10.00 per 1M).
   - **Claude Opus 5.5 (`07d0ed92`):** Uses `nanoeval`'s run-level metered `spend.model_usd` ($4,177.94 across all 310 attempts, including spend from the 5 unfinished rows), because Anthropic prompt caching mixes 5-minute ($5/1M) and 1-hour ($8/1M) cache-write TTLs per request.
   - **Harbor Hub baselines:** All 330 individual trial rows per baseline (66 tasks × 5 repeats) are included under `data/harbor/` with `cpu_subset: true|false`. Pass rates are recomputed strictly over the 310 CPU trials; cost per pass uses Harbor's published `total_cost_usd / successes` from `row.json`.
4. **Anti-contamination blocklist.** The two `nc-codex` runs (`3ae21058` and `731a3429`) ran with the 20-domain benchmark/leaderboard blocklist enabled (recorded in `run.json` under `web_blocklist`). The six Pi 1.8 runs (`1cb0d57b`–`2c228d21`) and the `nc-claude` Opus 5.5 run (`07d0ed92`) have `web_blocklist: null` in `run.json`.
5. **Cross-infrastructure comparison & per-trial failure notes.** Nanocode and Pi 1.8 ran on `nanoeval` (`ns` sandboxes, `thinking: max`); Codex and Claude Code baselines are Harbor Hub leaderboard rows (`reasoning_effort: max`) run on Docker infrastructure on earlier dates. Per-trial inspection shows that much of the apparent delta over Harbor rows reflects infrastructure differences rather than harness-only gains: on `formal-crypto`, all 10 Codex Harbor trials (5 Astra + 5 Sol) exited in 17–38 s (0/5 each) while both Nanocode and Pi 1.8 scored 5/5 on `nanoeval`; on Claude Code Opus 5.5, Harbor recorded 4 `OutputTokenExceededError`s (`photonic-waveguide-routing`), 1 `RewardFileNotFoundError` (`payments-pipeline-fix`), and 1 `AgentSafetyRefusalError` (`kv-live-surgery`). Consistent token × list recomputation over Harbor's reported 66-task token totals yields $6.57/pass (Codex Astra) and $1.64/pass (Codex Sol), vs. Harbor's published $6.87 and $1.72.

6. **Statistical uncertainty (task-clustered 95% bootstrap CIs).** Because the 5 repeats within each task share the same environment and task difficulty, confidence intervals in `scripts/plot_tb41.py` resample the **62 tasks with replacement** (keeping all 5 repeats of a sampled task together) across 20,000 bootstrap iterations and report the 2.5th and 97.5th percentiles. No single pairwise harness delta within a model family is statistically significant at `p < 0.05` at 62 tasks; the eval demonstrates parity across frontier models rather than claiming statistical dominance on accuracy.
7. **Harness-model adapters (`nc-codex` vs. `nc-claude`).** Nanocode pairs each model family with its matching tool schema and prompt conventions (`codex` adapter for GPT-6.2 Astra and GPT-6.2 Sol; `claude` adapter for Claude Opus 5.5). All 10 pairs run at `thinking: max` / `reasoning_effort: max`.
8. **Runner limits & reproducibility.** Every `nanoeval` run records its exact commit pins, sandbox/retry limits (`setupSec: 600`, `attachSec: 60`, `leaseSec: 60`, `claims: 3`, `stepRetries: 3`, `noDeadline: true`), and raw per-trial records under `data/nanoeval/runs/<run>/run.json` and `attempts.jsonl`. Run `python3 verify.py` to independently recompute every pass rate, error count, spend total, and cost-per-pass figure from raw trial records.

## Repository layout

```text
.
├── LICENSE-APACHE
├── LICENSE-MIT
├── README.md
├── verify.py                          # Standalone verification script (Python 3 stdlib only)
├── data/
│   ├── blog_table.json                # Expected numbers from the Nanocode 1.0 blog post
│   ├── pricing.json                   # Official API list pricing used in verify.py
│   ├── tasks.json                     # Canonical 62 CPU tasks + 4 excluded tasks + SHA-256 digests
│   ├── nanoeval/runs/<run>/
│   │   ├── run.json                   # Sanitized run metadata, build pins, config, spend summary
│   │   └── attempts.jsonl             # Raw per-trial outcomes, timing, token usage, failures
│   └── harbor/<pair>/
│       ├── row.json                   # Harbor Hub leaderboard row metadata & metrics
│       └── trials.jsonl               # All 330 individual Harbor trial records (62 CPU + 4 non-CPU)
└── summary/
    ├── trials.csv                     # Flat 3,100-row table (10 pairs × 62 tasks × 5 repeats)
    └── per_task.csv                   # 62 tasks × 10 pairs pass counts (0..5)
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
