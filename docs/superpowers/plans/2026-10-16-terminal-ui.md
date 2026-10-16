# Terminal UI implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline). Steps are TDD:
> each test is written and watched failing before the code.

**Goal:** `GET /engine/stats` and `POST /engine/config` on the moeStream server, and
`python3 -m tools.tui`, a curses screen that shows them and edits settings within the safety rails.

**Architecture:** engine side in one new module `moestream/control.py` (stats, live apply, rails,
TOML writer), wired into `tools/serve.py`'s existing `patch_server`; the screen in `tools/tui.py`
(pure `render` plus a thin curses loop). Stdlib only.

**Spec:** `docs/specs/2026-10-16-terminal-ui-design.md`.

## Global constraints

- Stdlib only (`curses`, `http.server`, `urllib`, `ctypes`, `secrets`); no new dependency.
- MLX state changes only on mlx-lm's generation thread (`_next_request`); the handler thread only
  queues and reads Python counters.
- Endpoints: loopback bind and loopback client only, bearer token from `$TMPDIR/moestream-<port>.token` (0600).
- Footprint cap 17 GB (`MOESTREAM_FOOTPRINT_CAP_GB`), margin 3.0 GB; swap limit 1 GB for growth.
- `/v1/*` behaviour unchanged. Never write into `../lagunaLab`.
- Real-weight run: `.gpu/gpu-run moe tools/watch.sh 4 17 ...`, 3 GB swap guard, ps check, per-run
  script copy, only when the coordinator/user schedules it.

## Review focus

1. A control request arriving mid-decode: applied after the request, never on the handler thread.
2. `memory_gb` up while the `Pressure` guard is shrunk, or after the tuner changed the split.
3. Server started with `--host 0.0.0.0` (extra argv passes through to mlx-lm): endpoints must be off.
4. TOML with comments, a key missing from the file (default in use), or a hand edit since startup.
5. A mixed request (one good live key, one refused key): nothing applied, nothing written.

---

### Task 1: stats

**Files:** create `moestream/control.py`, `tests/test_control.py`.

- `footprint_bytes() -> int`: `proc_pid_rusage(getpid(), RUSAGE_INFO_V2)` `ri_phys_footprint` via ctypes.
- `RequestLog`: `wrap(stream_generate) -> callable` records per request start time, TTFT (first
  yield), `prompt_tokens`, `prompt_tps`, `generation_tokens`, `generation_tps`, `peak_memory`;
  `in_flight`, `total`, last 10 rows.
- `engine_stats(model, cfg, log, tier=None, tuner=None, pressure=None) -> dict`: `stream_stats` +
  memory (footprint, MLX active/cache/peak, swap, caps) + KV (bits, sessions, tier chains, disk
  bytes, pending, failures, last restore) + requests + settings.
- Tests: fields present on the tiny model; counters move after `generate`; fake `stream_generate`
  timing; `footprint_bytes() > 0`.

### Task 2: live apply and rails

- `check(cfg, changes, *, model, pressure, tune, swap=swap_used, cap_gb=None) -> (live, restart, refused)`:
  every rail from the spec; all-or-nothing.
- `slots_for(cfg, memory_gb) -> int` from `budget.py`; `scale_split(split, total, floor=16, cap=E)`.
- `apply_live(model, knobs, live)`: `mlx_cache_gb` (`mx.set_cache_limit`), `lookahead`,
  `eviction`, `half_life`, `memory_gb` (`set_split(scale_split(...))`, raises the knob's slot cap).
- `Control.submit(changes) -> Future`, `Control.drain()` (called from `_next_request`).
- Tests: each live key changes the engine; `memory_gb` 4 -> 3 -> 4 slot totals and split shape;
  identical greedy tokens before/after each no-math change and after memory down-and-back; each
  refusal from the spec's list; mixed request applies nothing; drain applies queued changes in order.

### Task 3: TOML writer

- `write_keys(path, changes)`: replace or append `key = value` lines (TOML literals via a tiny
  encoder for str/bool/int/float), temp file + `os.replace`, re-read with `EngineConfig.read` first.
- Tests: one key edited, comments and order kept; a missing key appended; an invalid result refused
  and the file unchanged.

### Task 4: endpoints

- In `patch_server`: keep the model in a `MODEL` global (today only `TIER` holds it); wrap
  `server.stream_generate` with `RequestLog`; wrap `APIHandler.do_GET/do_POST` for `/engine/*`;
  write the token at startup; drain `Control` in `_next_request`.
- Loopback checks: `self.server.server_address[0]` and `self.client_address[0]` in `127.0.0.1`/`::1`.
- Tests: real `ThreadingHTTPServer` with the patched handler and a fake engine: stats JSON, config
  apply, 401 without/with wrong token, 403 on a non-loopback bind, `/v1/models` unchanged,
  `202 pending` when the drain does not run within the timeout.

### Task 5: the screen

**Files:** create `tools/tui.py`, `tests/test_tui.py`; docs: `docs/serving.md` (endpoints),
`docs/configuration.md` (live vs restart column), `docs/tools.md` (the UI).

- `render(stats, settings, pending, width) -> list[str]`; `Client(port, token_path)` with
  `stats()` and `apply(changes)` over `urllib`; `main()` curses loop, 1 s refresh, keys per the spec.
- Tests: `render` contains values, live/restart marks, refusal reasons, fits 80 columns; "server not
  running" screen; `Client` against the Task 4 test server.

### Task 6: real-weights gate (GPU, scheduled by the coordinator)

- `tools/tui_check.py`: the scripted client of the spec's gate (stats during decode, the three
  token-identity toggles, `memory_gb` 14 -> 12 -> 14, the two refusals, 1 Hz polling cost); writes
  `results/tui_check.json`.
- Run: `gpu-run moe tools/watch.sh 4 17 python3 -m tools.serve` plus the check, ~30 min, 3 GB swap
  guard; commit the result; then the user drives the screen once.
