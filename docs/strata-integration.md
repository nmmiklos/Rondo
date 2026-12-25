# Strata integration

How the orchestrator works together with [Strata](https://github.com/Niko1221/Strata), and how to switch it on. Read
in the source of release **0.1.90**, and in use since 2026-12-25 with a real server. What was seen there is marked as
*seen*. `strata.service` stands for the name of your unit, and Strata's profile is the JSON file that it is started with.

## What is used

| Request | What Strata does | How the orchestrator uses it |
| --- | --- | --- |
| `GET /health` | answers without a key and without touching the model: `service`, `model`, `loaded` | proof that this is the right server; whether the model is there. `loaded` becomes true only when the engine has reported that it is ready |
| `GET /status` | whether a request is running or waiting (needs the key) | information, and proof that the key is accepted. If it is not, a job is refused before anything is touched |
| `POST /unload` | checks for requests and unloads in one step; 409 if busy. Answers when the engine process has ended, after 47 s at the latest; 503 if it has not | asked again until the server is idle |
| `POST /load` | waits for its turn, then loads; 200 when ready, 503 with a reason otherwise | `/health` is watched meanwhile, because chat requests that came first are answered before `/load` is |

An unload carries on when nobody waits for its answer any more, and until the engine has ended `/health`
still says `loaded`. So after an unload without a clear answer, "it is loaded" proves nothing yet. Only
HTTP 4xx means that nothing was done, and only a `/health` that says `"loaded": false` means that the
model is gone. After any other answer to the unload the orchestrator watches for another
`llm_unload_s` whether the model disappears. **Do not set `llm_unload_s` below 50** (60 is the default),
or a slow unload could end unnoticed.

**A model that is being loaded is invisible.** While Strata loads for a chat message, `/health` says "not
loaded" and `/status` neither busy nor waiting (*seen*: a job was planned 2.5 s after such a message, with
12 GB of VRAM still free). Only `POST /unload` tells, with 409. So the orchestrator also asks a service to unload that
says it has nothing loaded, and waits for the message to be answered. A server that is there but does not say how it is
may be loading as well, so jobs are refused with `service_unreachable` until it does.

The model name in the configuration must be the one that `/health` reports. If another server is
listening on the port, the orchestrator treats the service as unreachable and does nothing to it.

`"lazy_load": true` has to be in Strata's profile. Then it keeps running after an unload and brings the model back
on the next request. That is the safety net if the orchestrator is gone.

Not supported: a Strata behind anything but a loopback address, and several slots (`--parallel` above 1 has not been
looked at). A second Strata with another model can be a second `[[services]]` entry, which has only been tried with
simulated ones.

## The load gate

A chat message that arrives while a job is using the GPU makes Strata load its model again. Then two
large models compete for one card, and at least one of them fails. The orchestrator notices this and
adds a warning to the job, but it cannot prevent it from the outside.

Strata can. It runs a command before it loads (`before_load`), and `ai-orchestrator gate` is made for
that. It exits with 0 if the model may be loaded and with 1 if a job owns the GPU. With `--wait` it
waits for the job first. These two lines belong into Strata's profile:

```json
{
  "before_load": ["/absolute/path/to/.venv/bin/ai-orchestrator", "gate", "--wait", "100"],
  "min_free_vram_mib": 12800
}
```

All parts of the command have to be strings, also the 100, and the last number must not be one. Strata does not
complain about a misspelled name, it ignores it.

What happens then:

- **A message during a job that ends within 100 s takes longer, that is all** (*seen*: two messages during a job of 10 s
  were answered after 11.4 and 13.0 s). Nothing moves in the chat until then. Strata answers one message after the
  other, so a second one waits for the first as well.
- **A message that is waiting when a job ends comes next.** Jobs that are still in the queue have to wait until the LLM
  is back and idle (*seen*: a message during the first of two pictures was answered after 19 s, and only then the second
  one was painted). The orchestrator knows of the message only while its gate waits. If that was too long and the client
  has to send it again, the next job may begin in between.
- **If the job takes longer**, Strata looks at the free VRAM and waits another 15 s. If the job holds more than about
  3,500 MiB, the client gets HTTP 503 with `Retry-After`, 115 s after the message. OpenCode tries again by itself
  ([measured](opencode-compatibility.md)). A mock holds nothing, so Strata loads next to one that takes longer
  (*seen* with one of 112 s: the job got a warning, nothing else happened).
- A message in the very moment of an unload can get an error inside an answer with HTTP 200 (read). Sending it again
  helps.

Why exactly these settings:

- **Not `before_load_strict`.** With it, a gate command that is missing or broken, or called with wrong
  options (exit code 2), would keep the model from loading, and the assistant would depend on the
  orchestrator being installed correctly.
- **`min_free_vram_mib`** is what decides when the gate gives up. Without it Strata would load anyway
  after 100 s. But Strata applies it to every load, also without a job and also when the LLM is to come
  back after one. So the number has to be one that only a second model can violate, and not a desktop with a browser.
- **12,800**, because the model that was used here, Muse-Glimmer 1.5 30B, does not fit into less. **Another model needs
  another number.** The engine uses 14,987 MiB, but 2.21 GiB of that are weights that it packs differently if there is
  room, presumably to be faster. Its log says how many, and its program has a routine that gives them up again. That
  leaves about 12,720 MiB (calculated, not tried). It also leaves 3,500 MiB of a card with 16 GB for everything else, of
  which the desktop uses about 250. A lower limit would be worse than none: an engine that dies three times within ten
  minutes is not started again for a while.
- **100 s** is below Strata's own limit for the command (`before_load_timeout_s`, 120 s by default).
- Strata must not be started with `--offline`, which forbids such commands.

The gate finds the lease in `$XDG_RUNTIME_DIR/local-ai-orchestrator`. If `paths.runtime_dir` is set in
the orchestrator's configuration, add `--runtime-dir` with the same path. `ai-orchestrator --config FILE gate`
finds it as well, but takes longer to start. The gate also writes there, to show that somebody is waiting. If Strata's
unit does not allow that, it still keeps the model from loading during a job, but messages do not go before the jobs in
the queue any more.

The gate is closed from the moment a job looks for free VRAM until its backend has stopped, and those of all other jobs
that run [in one go](../ARCHITECTURE.md#the-life-of-a-job) with it. There is one exception: while the job waits for the
LLM to finish an answer, the gate is open. Strata runs the command while the request in front is already being served,
so a closed gate would make both wait for each other.

It starts in a few hundredths of a second, and it fails open: any problem with reading the lease counts
as "go ahead". Leases of a simulation never close it.

## Looking at pictures only once

With an unload the LLM loses everything that it has read and seen. It reads fast. But if the image encoder runs on the
processor (`--vision-mode cpu`), it needs half a minute for every picture that is in the conversation, and the same again
after every job. The engine can keep what it has seen on the disk. Two more words at the end of `args` in Strata's
profile, then restart it:

```json
"--image-cache-dir", "/home/you/.cache/strata-images"
```

| The same question about the same picture | without | with |
| --- | --- | --- |
| for the first time | 26.3 s | 30.1 s, with the model being loaded |
| once more | 2.4 s | 2.6 s |
| after a job | **26.4 s** | **3.4 s** |

The LLM described a picture that came from the cache as well as before, and used no more VRAM. The option is not
documented. Its name was found in the program of the engine (`exe` in the profile), so look whether yours has it:
`strings PROGRAM | grep image-cache`. If it works, each load writes a line like this into the engine's log:

```text
image disk cache: 1 picture(s), 13 of 2048 MiB in … (removed: 0 unused over 30 days, …)
```

So a picture takes 13 MiB, there are never more than 2 GiB, and what has not been used for 30 days is removed. These files
are made from your pictures: treat the directory like the pictures themselves. The engine lets nobody else look into it.

## Switching it on, step by step

Each step can be taken back by undoing it. Nothing needs root. Commit what you have before you begin. From step 2 on
the LLM forgets the conversation it has in memory, which costs the next message in each chat some seconds. An answer
that is being written when Strata is restarted is lost.

1. **Observe.** Send a chat message first, so that the model is loaded. Start the daemon with
   [examples/observe.toml](../examples/observe.toml), and put `--config examples/observe.toml` in front of the other
   commands, too. Without it they look for the daemon of the simulation. Compare `status` and `resources` with what you know
   about the machine. `.venv/bin/ai-orchestrator --config examples/observe.toml plan image.generate prompt=x` should say
   that unloading is not allowed. An `obstacle` in `status` tells why Strata would refuse an unload, for example because
   `api_key_file` is not set. Stop this daemon again with Ctrl-C.
2. **The gate**, as described above. Keep a copy of Strata's profile, add the two settings, check the file with
   `python3 -m json.tool`, because Strata does not start with a broken one, and restart the Strata service. If it
   has failed three times, it needs `systemctl --user reset-failed strata.service` before the next start.
   Then send a chat message: the model has to load as usual, and
   `journalctl --user -u strata.service` has to say `before loading: …` and `open`, without
   `the before_load command failed`. This comes before the first job, so that a stray message cannot make two models
   compete for the card.
3. **First live job, with a mock backend.** Copy [examples/live.toml](../examples/live.toml) to
   `~/.config/local-ai-orchestrator/config.toml`, set `api_key_file`, start `.venv/bin/ai-orchestrator daemon`, and run
   `.venv/bin/ai-orchestrator submit image.generate prompt=test` while the model is loaded. The LLM leaves the GPU, a
   test image is made, the LLM comes back. That took 4 to 6 s here, and up to 20 s if the file of the model is no longer
   in the page cache. Check with `.venv/bin/ai-orchestrator journal` and with a chat message.
4. **Try the bad cases once**, still with the mock. It is done after half a second, so give it
   `options = { job_delay_s = 20 }` first and restart the daemon, which reads its configuration only once.
   - Ctrl-C in the terminal of `submit`: the job is cancelled, and the LLM comes back.
   - `kill -9` of the daemon during the job, then a new start: the job is reported as `interrupted`, and the LLM comes
     back.
   - A chat message during the job: its answer comes after the job has ended, and the job has no warnings.
5. **Ten jobs in a row, and an eye on the memory.**

   ```sh
   for i in $(seq 10); do .venv/bin/ai-orchestrator submit image.generate prompt=test || break; done
   .venv/bin/ai-orchestrator journal --limit 10 | jq -c '.transitions[].free_vram_mib'
   ```

   Compare `backend_stopped` from job to job: that is what was free while both models were gone. Here it was
   16,055 MiB every time. `starting_backend` can be lower, because the driver may still be
   giving memory back at that moment. If the number shrinks with every job, something keeps memory, and an image
   model would run into that sooner or later. `rocm-smi --showmeminfo vram` reads the same counter.

   Look at what the LLM got back as well. With less room it does not fail but packs fewer weights, and nothing
   else would tell. Every load writes a line into the engine's log (`log` in Strata's profile):

   ```sh
   grep -a iq_repack /path/to/the/engine.log | tail -n 11
   ```

   All of them should name the same numbers. For the model used here that is `repacked=239/239`.
6. **The real backend**: [install ComfyUI](backends/comfyui.md), put it into the configuration in the place of the mock,
   and restart the daemon. Now repeat `kill -9` from step 4. A mock has no process of its own, so only this shows that
   nothing is left on the card.
7. **Start it automatically** with [examples/ai-orchestrator.service](../examples/ai-orchestrator.service). From then on
   `systemctl --user restart ai-orchestrator.service` makes a new configuration or new code count. If the daemon dies,
   systemd starts it again: after a `kill -9` in the middle of a picture ComfyUI was gone at once, the new daemon
   was there after 5 s, and the LLM after 14 s.
8. **Connect OpenCode** by merging [examples/opencode.json](../examples/opencode.json) into
   `~/.config/opencode/opencode.json`, and copy the directories in [examples/skills](../examples/skills) to
   `~/.agents/skills`. T3 Code runs OpenCode and finds both there. `codemode` is off, because calling a tool directly is
   easier for a local model than writing JavaScript for it. If your permissions restrict `external_directory`, allow
   `~/.local/share/local-ai-orchestrator/artifacts/*`, or the assistant cannot look at its pictures
   ([details](opencode-compatibility.md)).

## Switching it off

In this order, and each part also makes sense alone:

1. Remove the MCP entry and the skills. The assistant no longer asks for anything.
2. `systemctl --user disable --now ai-orchestrator.service`. With a job running, it puts the LLM back before it
   exits.
3. Put the copy of Strata's profile back **and restart Strata**. Without a restart it keeps the old settings. The gate does
   no harm without the daemon: it is open.
4. Rename `~/.config/local-ai-orchestrator/config.toml`. Without it the daemon only simulates.
