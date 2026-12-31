# Roadmap

| Phase | State |
| --- | --- |
| 1. Core: workflow, GPU lease, recovery, MCP | **done**, in use with the real LLM since 2026-12-25 |
| 2. Images: ComfyUI with FLUX.2 [klein] 4B | **works** since 2026-12-25: new pictures and changes to existing ones. Below is what would make it faster |
| 3. Speech: Piper and whisper.cpp on the CPU | researched, interface ready, nothing installed |
| 4. Music and sound effects | implemented with ACE Music V1 Flash, live-tried 2026-12-31 (60 s and 180 s Hungarian songs); still `untried` until a listener confirms the vocals |

Video is not planned.

## Phase 2: images, what is left

A picture takes 18 to 42 s, and each further one that is asked for in the same moment 10 to 14 s. The model itself needs
1.5 s of that, so everything worth doing is about the rest.
In a chat there is more to wait for: the LLM has to read the whole conversation again, 11 s for the 16,000 tokens
that T3 Code begins with ([measured](docs/opencode-compatibility.md#t3-code)).

1. **Loading the LLM faster.** It takes 5 s if the file of the model is still in the page cache and up to 25 s if
   ComfyUI has pushed it out. Reading the file ahead while the picture is being painted could hide most of that. Measure
   first: both models together are larger than the RAM of this machine, and the reading must not slow down the painting.
2. **One ComfyUI for several pictures.** Pictures that wait for the GPU are painted while the LLM is away for the first
   one, but each still gets a ComfyUI process of its own, which starts and loads its models from the beginning: most of
   the 10 to 14 s. The second job in one process is what went wrong on this kind of card
   ([#18235](docs/backends/comfyui.md)). When that is settled, a parameter `count` for variations would be the
   simplest way.
3. **More than one input picture.** The model can combine several ("put this lamp on that table"). It needs a list of files
   in `ImageEdit` and a second `ReferenceLatent` in the workflow.
4. **Other models.** One more entry under `[[backends]]` with a model of its own is all the core needs. FLUX 3 Image
   Klein came out in December 2026. It is larger, needs 16 steps instead of 4, and has a licence of its own. (Read, not tried.)

## Smaller cards

What has to fit are the models, [not the prompt](docs/backends/comfyui.md#how-long-a-prompt-should-be). With a part of the
16 GB held by another program, it painted with [12, 8, 4 and 2 GiB](docs/backends/comfyui.md#smaller-cards): with today's
files down to 4 GiB, and with files half as large faster and with less. That page says what to set. What is left:

1. **A card that really is smaller.** What a simulation cannot show is listed there.
2. **Dynamic VRAM as the default.** With little memory it was faster, gave the same pictures, and did not hang in 34 jobs.
   But it keeps the files in the RAM, 17 to 19 GB of today's, and with those it has painted three times.
3. **The small files for everybody?** They paint faster, with 4 GB less of the RAM and of the card, and
   [about as well](docs/backends/comfyui.md#smaller-cards). But two of nine changes of pictures were less exact.
4. **The file that ROCm leaves after a crash of the driver**, 1.6 GB in the installation, which happened once.

The LLM has to become smaller as well, of course.

## NVIDIA

**Written, but not started on an NVIDIA card yet:** a probe that measures the card, a choice in the installer, and
[a guide](docs/nvidia.md) from a fresh Windows 11 to one picture and a report. The first card will have 4 GB. If it paints
there, NVIDIA becomes an experimental feature. What can come after that:

1. **Files for speed.** Before the RTX 40 series, a card has to unpack fp8 and fp4 before it calculates, which saves memory but
   no time. Files in int8 would be faster, but only third parties offer them. (Read, not tried.)
2. **A limit for the size of a picture** on a small card. Today only running out of memory shows it: with 2,000 MiB free,
   1024 x 1024 was painted and 2048 x 2048 was not (simulated on the AMD card).
3. **An LLM next to it.** Inside WSL2 that should work as it does on Linux. A server in Windows needs
   `networkingMode=mirrored`, because Rondo only talks to addresses of its own computer. (Read, not tried.)
4. **Recognising the card**, so that nobody has to choose `gpu.probe`: the files of amdgpu, then NVML, and
   [PyTorch](ARCHITECTURE.md#decisions-and-their-reasons) for every other card. Settings that suit the card can follow from that.

## Phase 3: speech

Details: [docs/backends/speech.md](docs/backends/speech.md). It is smaller than
phase 2 was: about 1 GB, no GPU, and the LLM stays loaded.

1. Piper with the voice `hu_HU-imre-medium`, one process per job.
2. whisper.cpp with `large-v3-turbo-q8_0`, one process per job.
3. Somebody who speaks Hungarian listens to the twelve test sentences in the plan and decides whether the quality is
   enough.
4. Numbers, dates and abbreviations need a Hungarian text preparation step. Piper reads them badly by
   itself.

Open: transcription needs a way to get audio in. Clients can only name files below `paths.input_dirs`.

## Phase 4: music

[docs/backends/music.md](docs/backends/music.md) describes the backend.
Live trials on 2026-12-31 produced a 54.96 s song in 126.2 s and a 179.72 s
song in 325.8 s. What is left is a listen: Hungarian vocal quality was not
judged from the waveform, so the backend stays `untried` until someone hears
it. See [UPDATE_LOG.md](UPDATE_LOG.md).

## Later, if there is a need

- **Keep CPU backends warm** between jobs. It would save the start of Piper or whisper.cpp for each
  request. The conductor would need a second, longer kind of lifetime for backends without VRAM.
- **Show the image in the tool result** instead of only its path. OpenCode can do it, but it puts the
  picture into the conversation for good.
- **llama.cpp as an LLM service.** In router mode its server can unload a model and stay, and
  `POST /models/unload?wait=1` answers when the process of the model has ended. (Read in its documentation, not tried.) That
  fits, and it runs on nearly every card.
- **Several cards.** `gpu.pci_address` names the one to use. Nothing chooses between them.
- **A probe that asks Vulkan** (`VK_EXT_memory_budget`). On the AMD card it was as exact as the driver's own files and took
  8 ms, without PyTorch. It needs a Vulkan driver for the card, which is the rule on a Linux desktop and not inside WSL2.

## Not tried yet

Reports are welcome, also if it simply works.

- Any graphics card but the RX 9070 XT.
- The installer of ComfyUI on another computer. So far it has installed AMD's and NVIDIA's packages once each, on the same one.
- The daemon as a systemd service after a real restart of the computer.
- Two real LLM services at once. With simulated ones it works.
