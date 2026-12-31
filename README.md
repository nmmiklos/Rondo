<p align="center">
  <img src="docs/images/banner.jpg" width="100%" alt="A violin leans on an old wooden chair with its bow in front of it, alone in warm light. Behind it the golden lamps and dark red seats of an empty theatre.">
</p>

# Rondo

**One graphics card, several local AI models. Your LLM makes room for the others and always comes back.**

A local language model that is worth talking to fills the graphics card, and an image model does not fit next to it.
Rondo lets them take turns. Your assistant calls a tool and leaves the card, the image model paints, the result is
checked, and the assistant is loaded again and shows you the picture.

In music, a *rondo* is a piece whose main theme returns after every episode. Here the theme is your LLM. Making sure
that it does return, also when something goes wrong in between, is what most of this program is about.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/in-one-go-dark.svg">
  <img src="docs/images/in-one-go-light.svg" width="100%" alt="Graphics memory in use over 53 seconds. The LLM holds 14.9 GiB and is unloaded at once when three pictures are asked for. They are painted one after the other, each with up to 13 GiB. After 45 seconds the LLM is loaded again.">
</picture>

## What it looks like

A conversation in [T3 Code](https://t3.codes) with Muse-Glimmer 1.5 30B on a Radeon RX 9070 XT, translated from
Hungarian:

> Make three different versions of a dragon sticker for my laptop.

<p>
  <img src="docs/images/dragon-1.jpg" width="32%" alt="Sticker: the head of a red and golden dragon">
  <img src="docs/images/dragon-2.jpg" width="32%" alt="Sticker: a small green dragon that holds a star">
  <img src="docs/images/dragon-3.jpg" width="32%" alt="Sticker: a black and golden dragon in the shape of an eight">
</p>

> Two more versions of the second one: one in red, and one that holds a heart instead of the star.

<p>
  <img src="docs/images/dragon-2-red.jpg" width="32%" alt="The same small dragon in red">
  <img src="docs/images/dragon-2-heart.jpg" width="32%" alt="The same small green dragon, now holding a heart">
</p>

The LLM wrote the prompts itself. Its answer with the first three pictures came after 95 seconds and the one with
the two changes after 75. Each time it was unloaded and loaded once.

## What it does

- **It brings the LLM back**, whatever happens to the job: failed, cancelled, out of memory, out of time, or Rondo
  itself killed in the middle. Each step is written down before it is taken, and the next start finishes what was
  interrupted. The tests kill the real program before and after every single step.
- **It keeps the conversation going.** Jobs that are waiting run in one go. A message that you send meanwhile only waits
  for the picture that is being painted and goes before the next one ([how](docs/strata-integration.md#the-load-gate)).
- **It speaks MCP** and has a command line. Three [skills](examples/skills) teach the assistant to write good prompts for
  new pictures, for changes, and for new songs. Before a song it lets you choose from a list what it should be like.
- **It keeps to itself.** No root, nothing that can be reached from the network, no telemetry, no uploads. The LLM server
  is asked to unload its model, but never stopped, and only processes that Rondo has started itself are ended.
- **It can be tried without any hardware.** GPU, LLM and backends can all be simulated.

## Is it for you?

| | |
| --- | --- |
| System | Linux with Python 3.12 or newer. 32 GB of RAM if you want pictures |
| Graphics card | AMD, because that is what it was tried on. The installer for the image model is made for the RX 9070 series with 16 GB; [less memory](docs/backends/comfyui.md#smaller-cards) has only been simulated on it. NVIDIA is [written, but not started on a card yet](docs/nvidia.md) |
| LLM server | [Strata](https://github.com/Niko1221/Strata). Another one can be added as [a class](src/local_ai_orchestrator/services/base.py) if it unloads and loads its model on request |
| Client | anything that speaks MCP. Tried with OpenCode 2.6 and T3 Code 0.1 |
| What it can run | pictures with [ComfyUI and FLUX.2 \[klein\] 4B](docs/backends/comfyui.md), and [music](docs/backends/music.md) with [ACE Music](https://acemusic.ai) V1 Flash. Two songs have come out of that so far, and nobody has judged the singing yet. Speech is [planned](ROADMAP.md). [One Python class](docs/adding-a-backend.md) adds another program |

**It is young.** It has been in use on one computer since December 2026. What was measured there, what was only read and
what is assumed is told apart in the documentation.

## Try it

Nothing real is touched: GPU, LLM and backends are simulated.

```sh
git clone https://github.com/nmmiklos/Rondo.git
cd Rondo
python3 -m venv .venv
.venv/bin/pip install -e '.[mcp]'
.venv/bin/ai-orchestrator demo
```

`demo` runs three jobs and prints every step: one that works, one that leaves the LLM alone because it only needs the
CPU, and one whose backend crashes.

The command carries the plain name of what it is, an orchestrator for local AI. The same with the real program
structure, in two terminals:

```sh
.venv/bin/ai-orchestrator --config examples/dry-run.toml daemon
```

```sh
.venv/bin/ai-orchestrator --config examples/dry-run.toml submit image.generate prompt="a red fox"
.venv/bin/ai-orchestrator --config examples/dry-run.toml journal
```

The "picture" is a test pattern with the word SIMULATED on it. `journal` lists the jobs, and with the ID of one it
shows every step. Ctrl-C ends the daemon. A dry run keeps its files in `dry-run/` below
`~/.local/state/local-ai-orchestrator` and `~/.local/share/local-ai-orchestrator/artifacts`.

## Use it for real

1. **The image model.** `scripts/install-comfyui.sh` downloads ComfyUI, a Python for it and the model: 19 GB to
   download, 25 GB on the disk (30 GB meanwhile), everything in one directory.
2. **The LLM.** [Follow the guide](docs/strata-integration.md). It begins with only looking, goes on with a simulated
   picture for which the LLM really leaves, and ends with a systemd user service. Two switches have to be set by hand
   before Rondo touches a real LLM.
3. **The client.** Merge [examples/opencode.json](examples/opencode.json) into `~/.config/opencode/opencode.json` and
   copy the directories in [examples/skills](examples/skills) to `~/.agents/skills`. T3 Code runs OpenCode and finds all
   three there. [What was measured](docs/opencode-compatibility.md) about their side.

## How it works

```mermaid
flowchart LR
    client["T3 Code, OpenCode"] -- chat --> llm["LLM server"]
    client -- "MCP" --> adapter["ai-orchestrator mcp"]
    adapter -- "Unix socket" --> daemon["ai-orchestrator daemon"]
    daemon -- "unload, load" --> llm
    daemon -- "start, stop" --> backend["ComfyUI, a new one for each job"]
    llm -. "may I load my model?" .-> gate["ai-orchestrator gate"]
```

The daemon keeps running while the LLM is away, so it does not matter that the model which has asked for the picture is
gone. The MCP call only returns when the LLM is back. The gate makes the LLM server wait if a message arrives while
somebody else has the card. [ARCHITECTURE.md](ARCHITECTURE.md) tells the rest: every step, what happens when it fails, and
why it was built this way.

## Commands

| | |
| --- | --- |
| `demo` | the simulation in one go, without a daemon |
| `try [NAME=VALUE …]` | paints one picture with your configuration, without a daemon, and writes a report that you can pass on |
| `daemon` | runs the orchestrator in the foreground |
| `mcp` | MCP server on stdin and stdout; started by the client, talks to the daemon |
| `check` | validates the configuration and prints it with all defaults |
| `status`, `resources`, `backends` | what is running, what is free, what is possible |
| `plan CAPABILITY NAME=VALUE …` | what a job would do, without doing it |
| `submit CAPABILITY NAME=VALUE …` | runs a job; Ctrl-C cancels it |
| `jobs`, `job ID`, `cancel ID` | what has been asked for, everything about one job, ending one |
| `journal [ID]` | the recovery journal: all jobs with the free VRAM, or every step of one |
| `recover [--dismiss]` | tries again to load an LLM that could not be restored, or gives up on it |
| `gate` | for the LLM server: may the model be loaded now? |

Exit codes: 0 success, 1 the job failed (or the gate is closed, or the LLM is still missing), 2 mistake
in the request or the configuration, 3 no daemon.

## Related projects

- [vhotseat](https://github.com/wandermyz/vhotseat) lets Strata and ComfyUI take turns through a hook on each side. It is
  a good choice if you work in ComfyUI yourself, or if your card is from NVIDIA.
- [llama-swap](https://github.com/mostlygeek/llama-swap) is a proxy for servers with an OpenAI-compatible interface. It
  starts the one that a request names and stops the others.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): how it works, what happens when something fails, and why
- [docs/strata-integration.md](docs/strata-integration.md): connecting the LLM server, step by step
- [docs/backends/comfyui.md](docs/backends/comfyui.md): pictures: installation, options, numbers, limits
- [docs/opencode-compatibility.md](docs/opencode-compatibility.md): how OpenCode and T3 Code treat a tool that takes long
- [docs/adding-a-backend.md](docs/adding-a-backend.md): with a complete example
- [docs/hardware-notes.md](docs/hardware-notes.md): the computer behind the numbers
- [SECURITY.md](SECURITY.md): what is protected against what, and what is not
- [ROADMAP.md](ROADMAP.md): what comes next
- [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [AGENTS.md](AGENTS.md) for coding agents

## Licence

[MIT](LICENSE). What the installer downloads has licences of its own, among them GPL 3.0 for ComfyUI and Apache 2.0
for FLUX.2 [klein] 4B.

Made with AI assistance. The pictures on this page were painted by Rondo.
