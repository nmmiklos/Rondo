# Changelog

## 0.1.0, not released yet

The first version.

- Jobs for the GPU take the place of the LLM and give it back, with a journal on disk, recovery after a crash, and a gate
  that keeps the LLM server from loading its model while a job is running.
- Jobs that wait for the GPU share one unload. A chat message that is waiting when a job ends goes before the next one.
- Pictures with ComfyUI and FLUX.2 [klein] 4B: new ones and changes to existing ones. An installer for the Radeon RX 9070
  series.
- Songs and instrumental music with ComfyUI and ACE Music V1 Flash. Two songs have been made with it, and nobody has
  judged the singing yet. The [update log](UPDATE_LOG.md) tells what was tried.
- LLM server: Strata.
- MCP server and command line. Three skills that teach a language model to write prompts. The one for music lets the
  user choose from a list first.
- `ai-orchestrator try` paints one picture without a daemon and writes a report for whoever has to find out why it did not
  work.
- Smaller cards: files of the model that are half as large, and options that say which files and how much memory.
- NVIDIA cards, not started on one yet: measured through NVML, with an installer and [a guide](docs/nvidia.md) for WSL2.
- Every other card on which ComfyUI runs can be measured through PyTorch, `gpu.probe = "torch"`. Tried on an AMD card.
- A simulation of all of it, for trying it out and for the tests.
