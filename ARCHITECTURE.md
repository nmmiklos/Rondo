# Architecture

Rondo is called *the orchestrator* here and everywhere in the code.

## The problem

One graphics card with 16 GB. The language model that you talk to fills it almost completely, and
an image model needs most of it as well. So whenever the LLM wants a picture, it has to leave the
card first, and somebody has to bring it back afterwards. That somebody cannot be the LLM, and
not the chat client either, because the chat client may be closed in the middle of it.

The orchestrator is that somebody. Its one promise is: **whatever happens to a job, the LLM comes
back.** Everything below follows from this.

## Overview

```
 T3 Code / OpenCode ───── chat ─────▶ Strata (Muse-Glimmer)
        │                                ▲
        │ MCP on stdin/stdout            │ GET /health, POST /unload, POST /load
        ▼                                │
 ai-orchestrator mcp                     │        thin adapter, one per client
        │                                │
        │ JSON-RPC on a Unix socket      │
        ▼                                │
 ai-orchestrator daemon ─────────────────┘        one per user, does all the work
   ├── Scheduler           accepts jobs, tells clients how they are going, cancels them
   ├── Conductor           takes one job from the plan to the restored LLM
   ├── ResourceManager     exclusive GPU lease; measures VRAM and RAM
   ├── ServiceSupervisor   unloads and loads LLM services
   ├── BackendRegistry     which backends exist and which of them work
   ├── Journal             what is about to happen, on disk before it happens
   └── RecoveryManager     finishes what a crash or a failed restore left undone
        │
        ▼
 backend process                                  one per job, ends with the job
```

| Module | What it is for |
| --- | --- |
| `capabilities.py` | what can be asked for, with validated parameters |
| `scheduler.py`, `store.py`, `models.py` | jobs and their stored state |
| `conductor.py` | the workflow of one job |
| `resources/` | GPU and RAM measurement, leases |
| `services/`, `supervisor.py` | LLM servers: inspect, unload, load |
| `backends/` | the backend contract, process supervision, ComfyUI, mocks, placeholders |
| `journal.py`, `recovery.py` | write-ahead journal and what is done with it after a crash |
| `inputs.py` | checks the files that a job reads, and gives the backend private copies |
| `artifacts.py` | checks output files and publishes them |
| `gate.py`, `locks.py` | lets the LLM server ask whether it may load now |
| `orchestrator.py`, `api.py`, `ipc.py`, `daemon.py` | wiring, the client API, the socket, the process |
| `mcp_server.py`, `cli.py`, `commands.py` | the two clients that are included |
| `trial.py` | `ai-orchestrator try`: one picture without a daemon, and a report about it |
| `config.py`, `paths.py`, `errors.py`, `logs.py`, `aio.py`, `wire.py`, `loopback.py` | used by all of them: settings, directories, error codes, log, time limits, JSON, HTTP on this machine |

## The life of a job

| What happens | Journal state |
| --- | --- |
| The model calls `submit_job`. The adapter passes it on. Capability, parameters and input files are checked, the job is stored. | |
| The job waits for the GPU lease, first come, first served. Every backend has one job at a time. | |
| A plan is made: measure the VRAM, ask the LLM services for their state. Input files are checked again and copied, because they could have been exchanged meanwhile. A job that can never work is refused **here**, while nothing has been touched. | `planned` |
| The LLM is unloaded. Strata refuses that by itself while it is answering someone (HTTP 409), so the orchestrator asks again until it is idle, for at most `llm_idle_wait_s`. One that says it is not loaded is asked as well, and first, because it may be loading just now, which nothing else tells. How it ended is written down for every service. | `releasing_services`, `services_released` |
| Free VRAM is measured until the backend fits, for at most `vram_release_s`. | |
| The backend is started and polled until it is ready. A failed start is tried a second time. | `starting_backend`, `backend_ready` |
| The job runs, with a time limit. | `executing` |
| Output files are checked, hashed and moved to their final place in one rename. From here on the job has succeeded, whatever happens to the clean-up. | `executed` |
| The backend is stopped, and its VRAM is measured to be free again. | `stopping_backend`, `backend_stopped` |
| Other jobs that wait for the GPU go first, one after the other, see below. | |
| The LLM is loaded, with several attempts, until `/health` says that it is ready. | `restoring_services`, `completed` |
| `submit_job` returns: files, warnings, state of the LLM. | |

The backend is stopped and the LLM is loaded no matter how the earlier steps ended. A job that needs no VRAM skips
everything that concerns the LLM: it takes one of the CPU slots, and the conversation goes on.

If there is enough free VRAM for a job, the LLM stays loaded. That is decided by measurement and
not by configuration.

**Several jobs in one go.** To load the LLM takes longer than most jobs, and the next job in the queue would only unload
it again. So the job that has unloaded the LLM (call it the first one) lets the others go first. Each of them goes
through all of the steps above, with a journal, a backend process and time limits of its own. It only finds nothing to
unload. The first one keeps the GPU lease the whole time and lends it out, the gate stays closed, and its own journal
stays open and says that it has to bring the LLM back. That is the point of doing it this way round: no duty is
handed over, so there is no moment at which a crash could lose it.

No further job begins, and the LLM comes back, as soon as

- a chat message waits at the [load gate](docs/strata-integration.md#the-load-gate),
- the LLM has been away for `llm_away_s` (300 s; 0 brings it back after every job),
- one of the jobs did not go well, was cancelled, or has a warning,
- the client of the first job cancels it, although its result is there,
- the LLM is loaded again, does not answer, or the next job would have to wait for its backend.

The jobs that are left begin after that, like any others. Whoever is done early hears about it when the LLM is
back, because the client is going to talk to that next. Only a job that is refused when its turn comes says so at once,
and nobody waits for longer than `resource_wait_s`.

## When something goes wrong

| What goes wrong | What happens |
| --- | --- |
| The backend does not start | second attempt within the same time budget, then the job fails; LLM restored |
| The backend is not ready in time | the job fails; LLM restored |
| The backend runs out of memory | recognised by its last output, reported as `backend_out_of_memory`; LLM restored |
| The backend crashes or hangs | noticed at once, or by the time limit; process ended with SIGTERM, then SIGKILL; LLM restored |
| The output is missing, damaged or has the wrong size | rejected, nothing is published; LLM restored |
| The disk with the files of a job hangs | after a minute the job fails with `disk_timeout`; LLM restored. An output that is checked too late is not published any more. Nobody waits longer than 5 s for the removal of old files, and never while holding the GPU |
| An input file is exchanged or removed while the job waits | the job fails before anything is touched |
| The LLM server would refuse the unload, because the API key is missing or wrong | the same |
| The user cancels | the backend is stopped, the LLM restored, and only then the job is reported as cancelled |
| The backend leaves processes behind, or is still running when its time to stop is over | they get SIGKILL before the LLM returns, and the job gets a warning. No process can be started for that job any more, and the next one of this backend waits until `stop()` has really ended |
| The LLM is busy for too long | the job fails with `llm_busy`, nobody's answer is cut off |
| The LLM is loading for a message when a job begins | the job waits for the answer to that message, then unloads the LLM |
| The LLM server is there but does not say how it is | the job is refused with `service_unreachable`, because the LLM may be loading. A server that is not running does not matter |
| The LLM server does not answer the unload, or not in a way that can be read | the job fails. The unload may still happen, so the LLM is watched for as long as one can take (`llm_unload_s`), and loaded if it disappears. If it was not loaded before, it is after this: better once too often than not at all |
| The LLM does not come back | the result of the job is kept, `llm: restore_failed` is reported, more attempts follow in the background; new GPU jobs are refused until it is back. After several jobs in one go each of them reports that |
| Something goes wrong in one of several jobs | the LLM comes back before the next one begins. The results of the others are kept |
| A chat message arrives during a job | with the [load gate](docs/strata-integration.md) it waits for the end of that job, and if it is still waiting then, no other one begins before the LLM is back; without it Strata loads the model, and the job gets a warning about the competition for VRAM |
| The MCP client disappears | the job goes on to its end, because the LLM has to be restored anyway |
| The daemon is told to stop | jobs are cancelled and the LLM is restored, then the daemon exits. An attempt to bring back an LLM that was missing before may finish as well. If one is still missing after `shutdown_grace_s`, the exit code is 1, and the next start goes on with it |
| The daemon crashes or is killed | the kernel ends the backend process with it; the next start reads the journal, removes leftovers and loads the LLM. Only then a client that asks about the interrupted job hears how it ended: it has failed, unless its result had already been recorded |
| The daemon never comes back | the LLM server is still running and loads its model by itself on the next chat message |
| The computer is restarted during a job | the journal entry is closed; the LLM server loads its model on the next chat message |
| The disk is full | no new job begins, because it could not be journalled. A job that is running still brings the LLM back, and its result is kept in memory until it can be saved |
| A journal file is damaged | it is never passed over. What can still be read counts, and a line that is missing altogether is noticed if those after it make no sense without it. If the file does not even name the services any more, `status` shows that until the owner decides. One that cannot be written either gets the ending `.damaged` after that, or it would look unfinished at every start |
| The job history cannot be used | the daemon works without one, and `status` says so (`history_problem`) |
| The configuration has another model for the LLM now, or no such service | nothing is loaded in its place; the owner decides. If the new model is there already, that is good enough, and the journal says which one it was |

"The owner decides" means `ai-orchestrator recover`, or `recover --dismiss` if that LLM is not wanted
back. New GPU jobs wait for that, unless the LLM is loaded again in the meantime.

What cannot be handled: a power cut or a kernel crash can lose the job, and a graphics driver that
hangs needs a restart of the machine. The journal still tells how far things had got. An adapter that
blocks the event loop with a synchronous call cannot be interrupted by any time limit.

The crash cases are tested by killing real processes with SIGKILL before and after every single
step, also of a job that runs while the LLM is away for another one
(`tests/integration/test_crash_matrix.py`). `tests/support/trouble.py` tells random stories in
simulated time, in which most of the above happens at once, and checks that the LLM is back in the end.

## The journal

One file per job in `<state_dir>/journal/`, one JSON object per line, flushed to the disk **before**
the action that it announces. After a crash the last line tells how far things can have got, so
recovery never has to guess.

| State | What may follow |
| --- | --- |
| `planned` | `releasing_services`, `starting_backend`, `completed` |
| `releasing_services` | `services_released`, `restoring_services` |
| `services_released` | `starting_backend`, `restoring_services` |
| `starting_backend` | `backend_ready`, `stopping_backend` |
| `backend_ready` | `executing`, `stopping_backend` |
| `executing` | `executed`, `stopping_backend` |
| `executed` | `stopping_backend` |
| `stopping_backend` | `backend_stopped` |
| `backend_stopped` | `starting_backend` (second attempt), `restoring_services`, `completed` |
| `restoring_services` | `completed`, `restore_failed` |
| `restore_failed` | `restoring_services`, `completed` |
| `recovering` | `restoring_services`, `completed` |
| `completed` | nothing |

`recovering` can also follow every state but `completed`: that is what the next start writes when it
finds an unfinished entry. Any other order is a bug and raises an error (`journal.py`).

Rules that keep recovery harmless:

- Only services that the interrupted job has unloaded, or may have, are loaded again. A note after
  each unload tells how it ended; where it is missing, the unload may even still be going on. If the
  LLM was not there before, nobody loads it. The model is named twice, in the first line and in the
  announcement of the unload. Only if both are lost is the configured model loaded without a comparison.
- Only processes that carry the marker of that job in their environment
  (`LOCAL_AI_ORCHESTRATOR_OWNER=<job id>`) are ended. The marker is read again after a handle of the
  process (pidfd) has been opened, so a process number that has changed hands cannot be hit.
- What is left of all the interrupted jobs goes first, and only then an LLM is loaded. One of them may have been running
  while the LLM was away for another one, which its first line names (`llm_is_away_for`). The order does not depend on
  that line, and not on the clock either.
- Jobs are not started again. Whoever wanted the result is gone, and a job that brought the
  orchestrator down once should not get a second chance unasked.
- `ai-orchestrator journal` shows it all, but the files can be read without it. They contain no
  prompts.

The free VRAM is written down as well: in the plan, before the backend starts, after it has stopped, and at
the end. A driver that keeps a little from every job would not make any of them fail for a long time.
`journal` puts these numbers side by side, so that it can be seen earlier.

## Resources

- **Used and free VRAM** come from the driver and include everything, also programs that know nothing about the
  orchestrator. The per-process list comes from there too and is only used to explain a shortage. For AMD they are files of
  amdgpu (sysfs). For NVIDIA it is NVML, the library behind `nvidia-smi`, in one session that stays open: starting
  `nvidia-smi` each time can take seconds. Of NVML only functions are called that look at something. (Read, and tried with a
  stand-in. No NVIDIA card was there yet.) Any other card is measured [through PyTorch](#decisions-and-their-reasons),
  which costs more and sees less.
- **Reserved** is something else: the GPU lease. One job at a time holds it. Inside the daemon it is
  a fair queue, against other processes it is a kernel file lock, which cannot go stale, since the
  kernel releases it when its holder dies. The holder can lend it to the next in the queue and gets it back when
  that one is done.
- **A safety margin** (`safety_margin_mib`) is added to what a job asks for.
- **RAM** is checked before a backend starts, because large models are loaded through it.

The resource manager measures and waits. It never ends a process that it did not start, and it has
no code that could change a clock, a voltage, a fan or a power limit.

## Interfaces

**MCP** (`ai-orchestrator mcp`): `submit_job`, `get_status`, `list_backends`, `inspect_resources`,
`get_job_status`, `get_job_result`, `cancel_job`. `submit_job` offers exactly the capabilities that
work right now. If there are none, the tool is not offered at all. If the daemon does not answer, it is
offered, and calling it tells what to do about that. Results of mock backends are marked as simulated in
the text that the model reads.

**Unix socket**: JSON-RPC 2.0, one JSON object per line, answered in order. `api.py` has the
complete list of methods. `wait_job` blocks for at most 60 s at a time.

**Command line**: a client of the same socket, plus `demo`, `try`, `check` and `gate`, which need no daemon. `try` takes
the same lock as the daemon, so that only one of them works with a journal.

## Decisions and their reasons

**Unload the model, never stop the service.** Strata can give up its VRAM and stay up. It then keeps
answering health checks, and it loads the model by itself on the next chat message. So even if the
orchestrator disappears for good at the worst moment, the assistant still works. Stopping the
systemd unit would need more rights and would lose that safety net. The price is that only servers
with such an interface can be managed: today Strata. llama.cpp's server would fit in its router mode, see the
[roadmap](ROADMAP.md#later-if-there-is-a-need).

**A daemon of its own.** T3 and OpenCode end their MCP servers when they close. If the job lived
there, closing a window would strand the LLM. The MCP adapter therefore holds nothing that matters.

**`submit_job` blocks until the LLM is back.** The model that calls the tool is the one that gets
unloaded. An early answer would make the client talk to a model that is not there. How OpenCode
handles long calls, cancellation and retries was [measured](docs/opencode-compatibility.md), not
assumed.

**The journal is a set of plain files and separate from the job database.** It has to be readable
when everything else is broken, and appending one line is the simplest thing that can be made
durable. Jobs are in SQLite, because they are queried. Losing the database would lose history,
never the LLM.

**One backend process per job.** When a process ends, the driver takes all its memory back. Every
other way of freeing VRAM relies on the backend being well-behaved. It costs start-up time, which
matters little next to loading the models. Keeping CPU backends warm may come later, see
[ROADMAP.md](ROADMAP.md).

**A card without a probe of its own is measured through PyTorch.** `gpu.probe = "torch"` works wherever ComfyUI does,
because the PyTorch of that installation answers (`torch.cuda.mem_get_info`), with the number that ComfyUI itself plans
with. Nothing of it is imported. A helper loads PyTorch once and makes a copy of itself for every question. The answer
comes when that copy has ended, so nothing of it is left on the card. A driver that hangs or crashes takes the helper with
it at most, and the next question gets a new one. Linux ends the helper together with the daemon, in whatever way that ends,
and it ends by itself after half an hour without a question. What was compared on the RX 9070 XT on 2026-12-25, with the LLM
loaded, with an empty card and while pictures were painted:

| Way | Free memory, next to sysfs | One question | What it costs | Where |
| --- | --- | --- | --- | --- |
| Files of amdgpu (sysfs) | | two small files | nothing | AMD on Linux |
| Vulkan, `VK_EXT_memory_budget` | the same to 0.1 MiB, 22 times out of 22 | 8 ms, or 25 to 82 ms in a process of its own | no device is opened, nothing on the card | where a Vulkan driver for the card is installed |
| PyTorch, a new process each time | 10 MiB less to 252 MiB more | 1.1 to 1.8 s | 738 MiB of RAM for that time, nothing on the card | wherever ComfyUI paints |
| PyTorch, a copy of a loaded helper | as above | 0.12 s | 650 MiB of RAM all the time, 285 of them its own | the same |
| ComfyUI's `/system_stats` | as PyTorch | | | only while a job runs, too late to refuse it |

PyTorch for ROCm said that 16,228 MiB of the empty card were free, whether the desktop held 66 or 248 MiB of it. So it does
not see what the desktop holds, and says more than is free when that is much. The safety margin has to cover that, which
the 512 MiB did. In a real daemon it took the place of sysfs for five jobs, and in `try` for one: the same decisions and
the same pictures. With CUDA, a question has to create a context for its 0.1 s, which takes memory of the card for that
time. (Assumed, not tried.) That is why `try` does not ask while a picture is painted.

sysfs and NVML stay the first choice where they exist: exact, free, and they name the programs. Vulkan would be the better
second choice on a Linux desktop. But the first card of another maker is a notebook inside WSL2, where Vulkan only reaches
the card through Mesa's `dzn`, which Ubuntu 24.04 is reported not to bring along (read, not tried). And a second runtime
would then judge memory that the first one uses. Not measuring at all would mean that a job only fails when the LLM has
already gone. Which probe to take is said in the configuration. Recognising the card is on the [roadmap](ROADMAP.md#nvidia).

**One job at a time per backend.** An adapter can then keep the state of its job in itself, which is what
everybody writes anyway. Several slots for CPU jobs help different backends to run side by side.

**Children die with the daemon.** A small launcher asks the kernel for that (`PR_SET_PDEATHSIG`)
before it becomes the backend. Without it a crashed daemon could leave an image model on the card,
and the LLM would not fit any more. Programs that the backend itself has started are not included. The
next start of the daemon ends those, before it loads the LLM.

**Cancellation is a request, not an exception.** A cancelled job must still stop its backend and
restore the LLM, so the job's own task is never cancelled from outside. It looks at a token at
defined points instead.

**A Unix socket instead of a port.** No token, no TLS, no conflict of port numbers, and a web page in
the browser cannot reach it. The kernel vouches for the user at the other end.

**The gate fails open.** Strata asks it before it loads the model. If it cannot find out, the answer is
"go ahead": a broken orchestrator must never be the reason why the assistant does not start. It is
also open while a job is only waiting: for its backend, because nothing has been touched yet, or for the
LLM to become idle, because the request in front of it may need the model first. While the gate makes Strata wait,
it holds a lock on a file next to the lease, which is how the orchestrator learns that somebody wants the LLM back.

**No pause in case another job comes.** The model that would ask for the next picture is the one that has been
unloaded, so nothing can come from it, and every single job would take longer. What is in the queue by the time a job
is done goes first, and an LLM that wants several files asks for them in one answer.

**Two switches for the real thing.** `mode = "live"` for the program and `allow_control = true` for the
service. Without both, the LLM is not touched. Every simulation, also one in live mode, uses directories
of its own, so that a simulated journal can never be taken for a real one. Without `[[services]]` in the
configuration there is a simulated LLM as long as the card is simulated as well. With a real card there is none.

**Python, asyncio, pydantic, and nothing else in the core.** The work is waiting, measuring and
starting processes. Python is what the AI backends come with, and the standard library covers HTTP to
loopback, SQLite, sockets and process handling. The MCP SDK is only needed by the adapter. A web
framework, a message queue or containers would add failure modes and solve nothing that is needed on
one computer.

**The event loop is allowed to do small blocking things.** Journal writes and SQLite updates
are short, and nobody notices if a status query waits for one of them. The files of a job are
another matter: they can be large, and on a disk that hangs. Whatever touches them, or a path that a
client has named, runs in a thread and has a time limit (`aio.on_disk`). So do measurements of the GPU, because a
driver in trouble can take its time, and requests to the LLM server. Each has threads of its own, because a disk that
hangs must not keep the LLM away.

## Limits

- The conversation survives an unload, because the client sends it again. The KV cache does not, so
  the first answer afterwards has to read the whole conversation again: 11 s for the 16,000 tokens that a
  chat in T3 Code begins with ([measured](docs/opencode-compatibility.md#t3-code)). For every picture in it, it is
  another 24 s, or 3 s if the engine [keeps what it has seen](docs/strata-integration.md#looking-at-pictures-only-once).
- Jobs share an unload only if they are in the queue in time. Two pictures that are asked for one after the other cost
  two reloads.
- A client can only cancel a job that it knows. Should the daemon need more than 90 s to confirm a
  submission, the MCP adapter gives up without having learned the number of the job; `get_status` lists
  it. The LLM comes back in any case.
- Free VRAM can be measured, but not defended. A game that is started during a job can still make it
  fail, though not the restore of the LLM once the game is closed.
- One GPU. The lease is per device, but nothing chooses between devices.
- Linux. AMD cards (amdgpu) are what it was tried with, and the probe for NVIDIA has not met one yet. Every other card is
  measured through PyTorch, which was only tried on the AMD card, and which does not name the programs that use memory.
- Processes of the same user are trusted, see [SECURITY.md](SECURITY.md).
