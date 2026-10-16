# Terminal UI: one screen for the engine's settings and live state

Status: draft for review (2026-10-16). Roadmap stage 3 (control UI); the user chose a terminal UI
over the web page the roadmap first named. Docs only; the implementation plan is
`docs/superpowers/plans/2026-10-16-terminal-ui.md`.

## Question

Can one terminal screen show what the running server is doing (speed, memory, expert cache, KV tier,
requests) and change the settings that can change without a restart, while refusing any setting
that would push the machine past the memory guard? Settings that need a restart are edited in
`moestream.toml` from the same screen and marked "restart needed"; the UI never restarts the
server (that is a GPU job, `gpu-run`).

## What already exists (reused, nothing new underneath)

- `EngineConfig.read` / `_check` (`moestream/config.py`): the one config file and its validation.
- Live knobs (`moestream/knobs.py`): eviction policy, half-life, slot split (`set_split`, shrinks
  before it grows, checks the slot cap), per-layer lookahead, read threads.
- `stream_stats(model)` (`moestream/layer.py`): hits, misses, hit rate, lookahead accuracy, read
  and write time, bytes read, slots per layer.
- `swap_used()` (`moestream/pressure.py`) and the `Pressure` guard (shrinks slots under memory
  pressure, regrows when calm).
- The budget (`moestream/budget.py`): fixed costs, KV per token by `kv_bits`, activation reserve,
  slot count for a `memory_gb`.
- The server hook `_next_request` (`tools/serve.py`): runs on mlx-lm's generation thread whenever
  it polls an empty queue. The tuner already does its work there; MLX state is only ever touched
  from that thread.
- The SSD tier `Store` (`moestream/kvtier.py`): chains, pending writes, failures, disk cap.

## Live vs restart-required

| setting | how it changes | notes |
|---|---|---|
| `memory_gb` | **live**, slots only | the slot count is recomputed from the budget with the KV and activation reserve unchanged; slots shrink or grow through `set_split`, scaling the current split (calibration shape kept); `mx.clear_cache()` after a shrink. Refused while the `Pressure` guard has slots shrunk |
| `mlx_cache_gb` | **live** | `mx.set_cache_limit`; 0 (uncapped) is refused live (the uncapped pool grows past `memory_gb`, configuration.md) |
| `lookahead` | **live** | every layer's `io.lookahead`, as the tuner's prefetch knob |
| `eviction`, `half_life` | **live** | the existing knobs. Read-only in the UI while `tune = true` (the tuner owns them) |
| slots per layer | **live**, read-only | shown; set only through `memory_gb` (or by the tuner) |
| `kv_bits`, `context_tokens`, `kv_sessions`, `kv_tier`, `kv_dir`, `kv_disk_gb`, `prompt_cache_entries`, `release_evicted_caches`, `wired_limit`, `calibration`, `pack_dir`, `port`, `thinking`, `tune` | **restart** | edited in the TOML, validated as at startup and against the budget, marked "restart needed" with the command to run |

A live change is also written to the TOML, so the next start keeps it (one place for settings, as
configuration.md says). Every live change is applied between requests: a change sent mid-request
waits for the request to end (the endpoint answers when it is applied, or `202 pending` after 5 s).

## What is displayed (refreshed every second)

- **Requests:** total, in flight, last request's prompt tokens, cached tokens reused (RAM or SSD),
  TTFT, prefill tok/s, decode tok/s, generated tokens; a short history of the last 10.
  Measured by wrapping mlx-lm's `stream_generate` (the single-request path quantized KV takes):
  its responses carry `prompt_tps`, `generation_tps`, token counts and `peak_memory`; TTFT is the time
  from the call to the first yielded token.
- **Memory:** process footprint (`proc_pid_rusage` `ri_phys_footprint` through ctypes, the number
  `top` and `watch.sh` read) against `memory_gb` and the footprint cap; MLX active, cache and peak;
  swap used. Bars, red past the cap's margin.
- **Experts:** hit rate over the last refresh window and since start (the UI differences the
  cumulative counters), total slots and min/max per layer, MB/s read from SSD, lookahead accuracy
  when lookahead is on.
- **KV:** bits, sessions reserved, live session tokens / `context_tokens`; tier on/off, conversations
  on disk, disk used / `kv_disk_gb`, pending writes, write failures, last restore (tokens, seconds);
  RAM prompt-cache entries.
- **Settings:** every key with its current value, a mark on the live ones, and "restart needed" on
  any edited restart key.
- **Tuner** (when `tune = true`): current trial and the last verdict.

## How the UI talks to the engine

Two endpoints added to mlx-lm's handler by `patch_server` (mlx-lm's `APIHandler.do_GET`/`do_POST`
wrapped; every other path goes to mlx-lm unchanged):

- `GET /engine/stats` → JSON of everything above, read from Python counters only (no MLX calls on
  the handler thread except `mx.get_*_memory`, which only read).
- `POST /engine/config` with `{"key": value, ...}` → applies live keys on the generation thread,
  writes all keys to the TOML; answers `{"applied": {...}, "restart": [...], "refused": {key: reason}}`.
  All-or-nothing: if any key is refused nothing is applied or written.

**Auth: localhost only.**

- The endpoints answer only when the server is bound to a loopback address (mlx-lm's default
  `127.0.0.1`), and only to loopback clients; otherwise `403`, even for `GET`.
- A random token is written at startup to `$TMPDIR/moestream-<port>.token` (mode 0600). Both
  endpoints require `Authorization: Bearer <token>`. This stops a web page in the user's browser
  from changing settings through `localhost:8081` (a browser cannot read the file), not only remote
  hosts. The UI reads the file.
- `/v1/*` (the OpenAI API pi uses) is untouched.

## The UI

`python3 -m tools.tui [--config moestream.toml]`: stdlib `curses`, no new dependency (`rich` is
installed but not needed; `textual` is not installed). The port comes from the config. Keys: arrows
to move, `enter` to edit a value, `a` to apply pending edits, `r` to revert them, `q` to quit. With
no server running the screen says so and still edits the TOML (every key then a restart key).

Rendering is a pure function `render(stats, settings, pending, width) -> lines`, so it is tested
without a terminal; the curses loop only draws lines and reads keys.

## Safety rails

Checked on the server (the UI shows the same reasons, but the server is the gate):

- **Footprint cap.** `memory_gb + 3.0 GB` must be at most the footprint cap: 17 GB by default (the
  `watch.sh 4 17` cap every measured run used), `MOESTREAM_FOOTPRINT_CAP_GB` to change it. The 3 GB
  margin is the measured footprint-over-MLX-peak (1.5-3.5 GB, configuration.md). On the 24 GB
  machine this allows up to 14 GB, the measured-safe setting; 20 GB (known to thrash) is refused.
- **Fixed costs.** `memory_gb` below resident weights + KV reserve + activations + the 16-slot floor
  per layer is refused with the shortfall, as load does.
- **Memory pressure.** Any change that grows memory (`memory_gb` up, `mlx_cache_gb` up) is refused
  while swap is above 1 GB or the `Pressure` guard has slots shrunk.
- **Restart keys** are validated by `EngineConfig._check` and against the budget for the new values
  (e.g. bf16 KV at 128k with two sessions does not fit at 14 GB: refused before it is written).
- **TOML writes** replace only the edited `key = value` lines (comments and order kept), through a
  temporary file and rename; the result must re-read through `EngineConfig.read`, else nothing is
  written.

## Tests (CPU, tiny model, in the existing style)

- Stats: `engine_stats` on the tiny model has every field; counters move after a generation.
- Request timing: a fake `stream_generate` that yields three responses gives TTFT, prefill and
  decode tok/s and token counts.
- Live apply: `lookahead`, `mlx_cache_gb`, `eviction`, `half_life` change the engine; `memory_gb`
  down then up changes the slot total by the budget's count and keeps the split's shape; greedy
  tokens on the tiny model are identical before and after `lookahead`, `mlx_cache_gb` and `eviction`
  changes and after `memory_gb` down-and-back.
- Rails: `memory_gb` over the footprint cap, under the fixed costs, while swap is high, while the
  guard is shrunk; `mlx_cache_gb = 0` live; an unknown key; a bad type; a restart key that does not
  fit the budget; `eviction` while `tune = true`; a mixed request with one bad key applies nothing.
- Auth: non-loopback bind disables the endpoints; missing and wrong token are refused; right token
  works; `/v1/models` still answers without a token.
- TOML writer: edits one key, keeps comments and other lines, refuses a result that fails `read`.
- Endpoints end to end: a real `ThreadingHTTPServer` with the patched handler and a fake engine.
- `render`: given stats, settings and pending edits, the lines contain the values, the restart
  marks and the refusal reasons, and fit the width.

## Gate

1. The suite passes.
2. **One real-weights run** (`gpu-run moe`, `watch.sh 4 17`, 3 GB swap guard, ~30 min): the server
   with the shipped config; a scripted client does what the UI does:
   - stats refresh while a fixed prompt decodes; TTFT and tok/s match the server's own log;
   - `lookahead` on and off, `mlx_cache_gb` 1.0 -> 0.5 -> 1.0, `eviction` lfu -> lru -> lfu: a fixed
     greedy prompt gives **identical tokens** before and after;
   - `memory_gb` 14 -> 12 -> 14 while idle: slot total drops and returns, footprint drops by about
     the slot bytes, decode tok/s back within 5% of before;
   - refused: `memory_gb = 18`, `mlx_cache_gb = 0`; nothing changes;
   - polling stats at 1 Hz during decode costs less than 2% decode tok/s;
   - no server error, no watchdog abort, footprint under the cap throughout.
3. The user drives the UI by hand once against the running server (the screen itself is not
   scriptable).

## Not in scope

- Restarting or launching the server from the UI (GPU jobs go through `gpu-run`).
- Changing restart keys without a restart (kv_bits and context_tokens reshape the KV cache).
- Remote access; any auth beyond the loopback check and token.
- Charts beyond bars and the 10-request history; the web page.
