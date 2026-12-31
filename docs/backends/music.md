# Music with ACE Music V1 Flash

**Implemented, live-tried, still `untried`.** A 60 s Hungarian trial (54.96 s WAV in 126.2 s)
and a 180 s Hungarian song (179.72 s WAV in 325.8 s) ran on an RX 9070 XT on 2026-12-31.
The code still reports `untried` until a listener confirms the vocals by ear. With the local
files and ffmpeg in place, that makes the backend eligible for live jobs. Dry-run mode never
runs it.

## Setup

Use the [local ComfyUI installation](comfyui.md). The default directory is
`~/.local/share/local-ai-orchestrator/comfyui` (or its equivalent under `XDG_DATA_HOME`).
Place the [ACE Music V1 Flash checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors)
in `models/checkpoints/` inside that directory. The image model files are unnecessary.
The daemon needs `ffmpeg` on its `PATH`. The backend runs offline and downloads nothing.

Add this entry if your configuration does not already include music.

```toml
[[backends]]
name = "music"
kind = "music"
job_timeout_s = 1800
```

## Request

Use `music.generate` for original songs or instrumental tracks.

| Parameter | Meaning |
| --- | --- |
| `prompt` | Required caption describing the sound in English, up to 4,000 characters. Name the language for non-English vocals. |
| `lyrics` | Optional lyrics with section tags such as `[Verse]` and `[Chorus]` on their own lines. Leave empty for instrumental music. |
| `duration_s` | Maximum length in seconds, 1 to 300, default 30. The song may finish earlier. |
| `seed` | Optional integer from 0 to 4,294,967,295. Rondo chooses one when omitted and uses it for the score, music tokens and sampler. |

The caption and lyrics together may contain at most 4,075 characters (the model
truncates at 4,096 with a fixed header). Rondo checks this before it releases the LLM.
The encoder reports the actual length used for sampling.

ComfyUI starts for one job and saves a FLAC recording in private staging. ffmpeg converts it
to a 48 kHz stereo WAV. Rondo checks the WAV and reports its measured duration. Only
`audio.wav` and the job manifest are published.

## Memory and time

The default budget is 13,500 MiB VRAM and 10,000 MiB RAM, chosen after live trials.
Untiled decode tried to allocate 12.25 GiB on the RX 9070 XT, and `tile_size=64`
still tried 6.12 GiB with only 2.96 GiB free, so the backend uses
`VAEDecodeAudioTiled` with `tile_size=32` and `overlap=16`.
Start with a short clip. A 180 s song took 325.8 s, so use `job_timeout_s = 1800`
rather than the default 900 seconds of job time.

If ComfyUI runs out of memory even on short clips, the official `acemusic` 0.4.4 package
with vLLM is a fallback to investigate separately. Rondo does not switch to it automatically.
