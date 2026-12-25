# OpenCode compatibility probes

Run from the repository root on x86-64 Linux with Landlock network rules (ABI 4+),
libseccomp, Git, `/usr/bin/opencode` and the repository virtual environment with
MCP 2.3.0 installed. No downloads or local model service are needed.

```sh
nice -n 19 ionice -c3 .venv/bin/python -EBs tests/compat/opencode/run.py
```

Append scenario names to run a subset, for example `--keep default direct timeout abort`.
Use `--help` for the list and `--jobs 1` through `--jobs 4` for concurrency (default 4).
The four long calls sleep for 75 seconds each. This is an opt-in script outside the
pytest suite. See the [measured results](../../../docs/opencode-compatibility.md).

- `default`, `search` and `code-*` leave Code Mode unset. Other cases disable it.
  `-text` declares text-only input. `image` includes text and a PNG, `png` only a PNG.
- Each case starts with `debug paths` in a fresh temporary home and project.
  OpenCode gets an allowlisted environment, simulated local provider and MCP peer.
  Landlock restricts TCP destination ports. Standalone OpenCode chooses a random
  private server port, so it needs the ephemeral range too. Ports 8080–8082 are
  excluded. Datagram sockets are blocked. Only loopback URLs are configured.
- The runner checks session completion or expected interruption, MCP call counts,
  result delivery for long calls, retry history and the default/direct schemas.
  It prints measured output for inspection. A changed observation can be useful
  even if a check fails. No GPU backend or real LLM is exercised.
- By default temporary files are removed. `--keep` prints a private directory in
  `/tmp` and retains each case's `paths.txt`, CLI `stdout` and `stderr`,
  `events.jsonl` (including full simulated provider request bodies) and
  `wire.jsonl` (both MCP directions, handler lifetime, signals and EOF).
  Compare `t` values directly across files within a case (monotonic seconds).
  CLI timestamps and `nextRetryAt` are Unix milliseconds. Keep raw logs local.

## Real daemon and MCP adapter

```sh
nice -n 19 ionice -c3 .venv/bin/python -EBs tests/compat/opencode/e2e.py
```

[The end-to-end runner](e2e.py) uses the same confined OpenCode and scripted
provider, the installed `ai-orchestrator` commands and a private copy of
[the dry-run configuration](../../../examples/dry-run.toml). The daemon has no
TCP destinations. GPU, LLM and backend work are simulated. Cases run serially.
Use a short temporary directory for the Unix socket.

Append any of `image sigint abort broken invalid missing offline pair restart`.
The two interrupts and the daemon restart use a longer mock delay so the
runner can intervene during execution. Only `abort` attaches to `serve`.
`--keep` retains provider requests, daemon observations and timings in
`events.jsonl`, CLI output, path checks, daemon logs when present and
`xdg.json` for the two environment probes. Private homes are removed.
See [Q9](../../../docs/opencode-compatibility.md#q9-the-real-orchestrator).
