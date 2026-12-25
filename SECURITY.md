# Security

This program runs on one computer, for one user, with that user's rights. It needs no root and asks for
none.

## Who is trusted with what

| | |
| --- | --- |
| **The owner** and the configuration file | trusted completely. The configuration names the programs that are started |
| **Other processes of the same user** | trusted, because they could change the files or end the daemon anyway |
| **The language model** | **not trusted.** It may be confused, or follow instructions in a web page or a file that it has read. Everything it sends is treated as untrusted input |
| **Backends** | trusted to run, but not to be correct. Their output is checked. They are not confined, see below |
| **Other users of the computer, web pages in the browser, the network** | not trusted, and have no access |

## What a language model can do through this

It can start one of the configured kinds of jobs with parameters within fixed limits, look at status and
results, and cancel jobs. It cannot

- run a command, name a program, or pass options to one. No tool and no method of the socket takes such a
  thing, and nothing here uses a shell;
- choose a workflow file, a model file or an output path. `workflow` and `voice` are names that the
  backend looks up in its own configuration;
- read arbitrary files. Input files must be below the artifact directory or a directory in
  `paths.input_dirs`, must not be hidden there, and must be images or sound going by their names. Pictures
  also have to begin like one, so a file with secrets does not become one by its name. Links are
  resolved first. When the job begins, the check is repeated on the opened file, and the backend gets a
  private copy of that;
- unload the LLM, except as part of a job. It can use neither `recover --dismiss` nor the journal;
- turn on real service control. That takes two settings in the configuration file.

It can waste time: up to 16 jobs may be queued, each with a time limit, and GPU jobs keep the LLM away. In
between it comes back: after the job that is running, if a chat message is waiting then, and at the latest
after the one that is running when `llm_away_s` is over. The daemon accepts 64 connections at a time and
closes those that are silent, or do not read their answers, for a minute. Tool calls show up in the
client, where they can be interrupted or be made subject to approval.

## Access

- The daemon opens no network port. Clients use a Unix socket with mode 0600 in a private directory, and the
  daemon asks the kernel which user is at the other end.
- **ComfyUI does, while it makes a picture**: a port of the loopback interface, a different one for each job. It knows
  no password, so until the job ends every program on this computer, also of another user, could use it: see the prompt
  and the pictures of this job, or have it paint something else. It turns away requests from web pages
  of other origins, runs without custom nodes, and has no access to services on the internet
  ([flags](docs/backends/comfyui.md#how-a-job-runs)). A prompt is only sent if the program at that port names the
  arguments of this ComfyUI. That excludes mix-ups, not malice.
- HTTP requests go to loopback addresses only. That is checked in the configuration and again before
  every request. Proxies and redirects are not followed.
- The LLM server must report the configured model name before anything is sent to it that changes its
  state.
- Directories are created with mode 0700, files with 0600. Directories of other users are refused.

## Processes

- Backends are started from an argument list, never through a shell, with an absolute path from the
  configuration.
- They inherit only a few harmless variables. Secrets in the daemon's environment are not passed on.
- Only processes are ended that carry the marker of the job in question. An unknown program that uses the
  GPU is reported and left alone.
- **Not confined:** a backend runs with all rights of the user. Install only backends and models that you
  would also run by hand. Model files in pickle formats (`.ckpt`, `.pt`) can contain programs, so prefer
  `.safetensors` and `.gguf`. ComfyUI runs without custom nodes for the same reason, and
  [the installer](scripts/install-comfyui.sh) checks its commit and the checksums of the models. The Python packages
  come from the index of AMD or PyTorch and from PyPI, in fixed versions, but without a check of what is in them.

## Output files

A backend writes into a private staging directory. A file is published only if it is a regular file with
the expected name, below the size limit, and of the right structure: checksums, complete pixel data and
size for PNG, header and length for WAV. That protects against broken results. It is not a virus scanner.

## Secrets and private data

- The API key of the LLM server stays in its file. It is read when it is needed, is never part of the
  configuration, and is removed from log messages.
- Prompts and parameters are stored in the job database and in a `manifest.json` next to the result, both
  readable by the user only. They are not in the pictures themselves, which you may want to pass on, and
  they are not written to the log or to the journal. Backend programs may log
  prompts themselves, into `<state_dir>/logs/`. If one of them crashes, whoever asked for the job gets to
  read its last output (`details.last_output`); log and journal do not contain it.
- If you let Strata [keep what it has seen](docs/strata-integration.md#looking-at-pictures-only-once), it writes data made
  from the pictures in your conversations to the disk, readable by the user only, and removes what has not been used for
  30 days. That is an option of Strata, and nothing here switches it on.
- When the daemon starts it removes old jobs and journal entries (all but `limits.keep_jobs`) and old
  output of backends (all but 50 files). **Results are never deleted.** Remove them yourself.
- Nothing is sent anywhere. There is no telemetry and no update check.

## Hardware

There is no code that changes clocks, voltages, fans or power limits. Sensors are only read.

## If you find a problem

Please do not open a public issue for it. [A private report](https://github.com/nmmiklos/Rondo/security/advisories/new)
can only be read by the maintainer. The button for it is on the page of the repository under **Security**. This is a hobby project by one person, so an answer can take some days.
