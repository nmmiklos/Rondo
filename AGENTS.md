# AGENTS.md

Rules for every coding agent (and human) working in this repository. Read this
before running anything. The machine this project is developed on is somebody's
daily desktop with a working local assistant on it; breaking that assistant is
worse than not finishing a feature.

## Hard rules

1. **The real LLM service is off limits.** Do not send anything except
   `GET /health` to the local inference servers (ports 8080, 8081, 8082 on
   loopback). No `/unload`, `/load`, `/v1/vram`, `/slots/*`, `/settings`,
   `/config`, and no inference requests. Tests use the fake server in
   `tests/fakes/`.
2. **No service management.** No `systemctl start|stop|restart|enable|edit`, no
   signals to processes you did not start yourself.
3. **No GPU work** when you work on this project: no model loading, no
   image/speech/music generation, no benchmarks, no stress tests. Reading sysfs is
   fine. A picture that the owner asks for in a chat is not work on the project. That
   is what the tool `orchestrator_submit_job` is there for.
4. **No hardware tuning.** Never write to LACT, `/sys/class/drm`, fan, clock,
   voltage or power controls.
5. **No sudo**, no system packages, no changes to unit files.
6. **Write only inside this repository or a temporary directory.** Never modify
   `~/.config/opencode`, `~/.agents`, `~/.t3`, `~/.codex`, `~/.claude`,
   `~/local-ai-eval` or anything under `/mnt`.
7. **Do not read personal data you do not need**: chat databases, memory files,
   API keys. Never print, log, copy or commit a secret.
8. **Nothing leaves the machine.** No `git push`, no publishing, no uploads.
   Do not commit unless the owner asked for it.
9. **No large downloads** (model weights, containers). Small, pinned developer
   packages into `.venv` are acceptable.
10. **Stay quiet.** The machine may be unattended at night. Run test suites and
    other CPU work as `nice -n 19 ionice -c3 …`, with at most 4 parallel
    workers, and never leave a process running when you finish. `/tmp` is kept in memory
    here, so what piles up there pushes the assistant into swap. The tests of this project leave nothing
    there. A script of your own removes its files even if it fails or is stopped, and if it needs much
    space, it uses `/var/tmp`, which is on the disk.

Only the owner can lift one of these rules, explicitly, and for one session. It then
applies to what they named and to nothing else.

## Honesty rules

- Never report a test as passing unless you ran it and saw it pass.
- Mark a backend `available` only after it has been exercised for real. Mocks
  are labelled `simulated` everywhere they surface.
- Separate what was measured from what was read in source and from what is
  assumed.

## Layout

```
src/local_ai_orchestrator/   the program; ARCHITECTURE.md says what each module is for
tests/unit, tests/integration
tests/fakes/                 a fake Strata server, a fake ComfyUI, a fake sysfs tree and a fake NVML
tests/support/               the simulated world, the daemon process, virtual time
tests/compat/opencode/       probes against the installed OpenCode, run by hand
tests/compat/comfyui/        writes down what the installed ComfyUI accepts, run by hand
scripts/                     the installer of ComfyUI and its model
examples/                    configurations, systemd unit, OpenCode entry, skills, example backend
docs/                        integration guide, backends, measurements, hardware notes; images/ for the README
private/                     notes about one machine, never committed
```

## Commands

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[mcp,dev]'
nice -n 19 ionice -c3 .venv/bin/python -m pytest -n 4      # everything, about 20 s
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
.venv/bin/ai-orchestrator demo                             # see it work, all simulated
```

All of these have to be clean before a change is finished.

## What must stay true

These are the promises of the project. A change that breaks one is wrong, however good
the reason seems.

1. **The LLM comes back**, whatever happens to the job. Clean-up steps never depend on
   each other's success.
2. **Journal first.** What changes a service or starts a process is on disk before it is
   done (`Transition.record`), and how each unload ended is noted afterwards. Clean-up uses
   `record_if_possible`, because restoring the LLM matters more than writing that down.
3. **Refuse early.** Every reason to refuse a job that can be known in advance is checked
   before the LLM is touched.
4. **Only our own processes are ended**, recognised by the owner marker. Everybody else's
   are reported.
5. **Unload, never stop.** LLM services are not stopped or killed.
6. **Two switches** protect the real LLM: `mode = "live"` and `allow_control = true`.
   Simulated state never mixes with real state.
7. **Input from a model is untrusted.** It never reaches a command line, a shell, or a path
   that was not checked.
8. **The gate fails open.** A broken orchestrator must not keep the assistant from loading.
9. **No code that changes hardware settings.**

## Conventions

- The core needs pydantic and the standard library. A new dependency needs a reason in
  ARCHITECTURE.md. The `mcp` package may only be imported in `mcp_server.py`, and `gate.py`,
  `locks.py` and `launcher.py` only use the standard library.
- Every wait has a time limit (`aio.bounded`, `aio.poll_until`). Every error a client can see
  is an `OrchestratorError` with a code.
- The files of a job, and paths that a client names, are only touched through `aio.on_disk`.
- Comments say why, not what. Names do the rest.
- A new backend needs no change in scheduler, conductor or resource manager. If it seems to,
  the contract in `backends/base.py` is the place to talk about.
- Code of others (backends, services) can raise anything, cancel itself, or never return.
  Await it through `aio.bounded`, which makes an ordinary error of all that.
- What others say (error messages, names of files) need not be valid Unicode. It goes through
  `wire.plain` before it is stored or sent; `OrchestratorError` does that by itself.
- Prompts do not go into the log, the journal or the message of an error. `details` of an error may hold the
  last output of a backend, which only the client gets to see.

## Tests

- `async def` tests run in virtual time: `await asyncio.sleep(3600)` takes no time at all.
  Tests with real processes, sockets or files being waited for are marked `realtime`.
- `w = await world(mock={"fault": "crash"})` gives a complete orchestrator with a simulated
  GPU and LLM. End each test with `w.assert_as_before()`.
- `w.when("executing", action)` does something at exactly that step.
- Anything that touches the order of steps also has to pass `test_crash_matrix.py`, which kills
  the real program with SIGKILL before and after each of them, and a few hundred random stories:
  `.venv/bin/python tests/support/trouble.py 1 300`.
- No test may read the real configuration, the network, the GPU or a real LLM server.
  `conftest.py` redirects all directories.
- Do not report a test as passed without having seen it pass.

## Documentation

Keep it short and true. What was measured, what was read in a source, and what is assumed
must be told apart. `tests/integration/test_examples.py` checks links, commands, example
files and the table of journal states.
