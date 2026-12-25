# Adding a backend

A backend is one class. The scheduler, the resource manager, the recovery and the MCP server do not
need to know about it. [examples/example_backend.py](../examples/example_backend.py) is a complete one
for a command line program, and the tests run it.

## The contract

```python
class MyBackend(Backend):
    kind = "my-backend"  # used in the configuration
    capabilities = frozenset({Capability.IMAGE_GENERATE})
    options_model = MyOptions  # validated settings of the owner
    summary = "One sentence for people and models."

    def availability(self): ...  # can it work here? If not, why?
    def requirements(self, capability, params): ...  # peak VRAM and RAM of this job
    async def start(self, run): ...  # begin starting up
    async def is_ready(self): ...  # polled until true
    async def execute(self, run): ...  # do the job, return the files
    async def unexpected_exit(self): ...  # return only if the backend has died
    async def stop(self): ...  # release everything
```

What the orchestrator takes care of, so that a backend does not have to: unloading and restoring the
LLM, the GPU lease, time limits, cancellation, retries of a failed start, progress messages to clients,
checking and publishing files, and everything that follows a crash.

What it expects in return:

- **One object, one job at a time.** There is one object per entry in the configuration, and it never
  gets a second job before `stop()` has ended, even if that takes longer than allowed. It may keep the
  state of its job in itself.
- **Nothing blocks.** All methods run in the event loop that also brings the LLM back. Use `await`, and
  `asyncio.to_thread` for whatever takes longer than a moment. No time limit can interrupt a
  synchronous call. Files in the staging directory are written with `aio.on_disk`, because a disk can hang.
- **Threads have time limits of their own.** Nobody can stop a thread. When its step is cancelled it goes
  on unnoticed, possibly into the next job. So whatever runs in one has to give up by itself, sooner than
  the step it belongs to. `loopback.call_json` does.
- **`availability()`** is cheap and changes nothing. Check that the programs and model files exist. Only a
  backend that says "available", "untried" or "simulated" is offered to a model. The others are listed with their reason.
- **`requirements()`** is honest about the peak. `vram_mib=0` means that the job runs on the CPU and the
  LLM stays loaded. The safety margin is added by the orchestrator. It is asked when a job is submitted, so it is also
  the place to refuse parameters that this backend does not know, before anything is touched. `with_less` says what to
  change on a computer that can never have that much, and becomes the hint of that refusal.
- **`start()`** uses [`SupervisedProcess`](../src/local_ai_orchestrator/backends/process.py) for every
  process, with `owner=run.job_id`. Only then can the process be found and ended after a crash.
  `argv` is a list that starts with an absolute path. There is no shell anywhere.
- **Input files** in `run.params` are private copies in `run.staging_dir`, already checked for size and
  place. Of the content only the first bytes are known, and only for pictures. They may be changed, and disappear with
  the job.
- **`execute()`** writes only into `run.staging_dir`, returns the files as `Draft`s, and names what
  they must look like (`{"width": 1024, "height": 1024}`). The files have to be complete by then: they are
  checked before the backend is stopped. Whatever else is in the directory is not published and
  disappears with the job. Results that are not files, such as a transcript, go into `Result.output`: a
  JSON object, at most 1 MiB. It can be cancelled at any `await`.
  Report progress with `run.report(0.5, "step 2 of 4")`, from the event loop and not from a thread.
- **`stop()`** is called after every start, also after a failed one, and possibly twice. It must work
  however broken the backend is. Ending the process is the only reliable way to free VRAM. After
  `timeouts.backend_stop_s` (30 s) the orchestrator goes on without it and kills what is left of the
  processes of this job.
- **Text from the user or the model never goes on a command line.** Every user of the machine can read
  arguments, and a prompt that starts with a dash would be taken for an option. Use a file in the
  staging directory, or the body of a request to a loopback port.
- **Servers listen on 127.0.0.1 only**, on a port from `loopback.free_port()`.
- **Errors** are `OrchestratorError`s with a code from `errors.py`. `crashed(name, how)` is for a process that has
  died and `failed(name, how, said)` for a server that reports a failure. Both recognise running out of memory. Messages go into the log and the journal, so no
  prompt and nothing that a program has printed belongs into one. `details` is for that: only the client
  gets to see them.

New kinds of files need a validator in `artifacts.py`. New kinds of work need an entry in
`capabilities.py` with a parameter model, which also names the parameters that are files to read
(`input_files`) and what kind of file each is (`FileKind`: its suffixes, and how it begins). Both are small and shared by
all backends.

If a model has to know more than the names of the parameters to ask for something well, write a skill for it
([examples/skills](../examples/skills)) and name it in `_SKILLS` in `mcp_server.py`. The description of the tool then sends
the model there first. Without that it was seen to skip the skill.

## Making it known

Inside this repository: import the class in `backends/registry.py` and add it to `BUILT_IN`.

From a package of your own: no change here at all. Install it in the same environment and declare an
entry point in its `pyproject.toml`:

```toml
[project.entry-points."local_ai_orchestrator.backends"]
my-backend = "my_package.backend:MyBackend"
```

An entry point is only imported if the configuration names its kind. Then configure it:

```toml
[[backends]]
name = "painter"
kind = "my-backend"
job_timeout_s = 300
options = { program = "/opt/painter/bin/paint", vram_mib = 9000 }
```

`ai-orchestrator check` validates the file, and `ai-orchestrator backends` shows whether the backend is
usable. If several backends can do the same, the first real one in the configuration is used. A client
can also name one.

## Testing it

1. **Without the real program.** `tests/integration/test_examples.py` shows how: a small script takes
   the place of the program, and `world(backends=[…], mode="live")` provides a simulated GPU and LLM.
   Test at least success, a crash, running out of memory, and cancellation, and finish each test with
   `w.assert_as_before()`.
2. **For real, with the owner present.** Measure the peak VRAM and put that into `requirements()` or
   the options, not the number from a model card.
3. Only then let `availability()` return `AVAILABLE`. Until then the class stays `PLANNED`, as in
   `backends/planned.py`.

## If it is a server

[`backends/comfyui.py`](../src/local_ai_orchestrator/backends/comfyui.py) is the example from real life, in about 300
lines: a server on a free port for each job, a job as JSON, polling for the result, and errors in the words of the
server. Its tests run against [a small imitation](../tests/fakes/comfyui.py) of the server that only accepts what
[a script](../tests/compat/comfyui/record.py) has recorded of the real one. `MockWorker` in `backends/mock.py` is
the same in small.

A server that is shared with other programs and must not be stopped is a different case. It has to
release its VRAM on request, prove it, and implement `clean_up_after_crash()`, because its process
does not carry the orchestrator's marker. That is called before the LLM is loaded, never while another
job uses the backend, and again if it fails, as long as the LLM is still missing. Avoid this if you can.
