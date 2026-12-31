# Music with ACE Music V1 Flash

**Implemented and tried, but it still calls itself `untried`.** On 2026-12-31 it made two songs with
Hungarian lyrics on an RX 9070 XT:

| Asked for | Got | Time of the job |
| --- | --- | --- |
| 60 s | 54.96 s | 126.2 s |
| 180 s | 179.72 s | 325.8 s |

Both were only checked as waveforms: no silence and no gaps. Nobody has judged the singing yet, and
that is what `untried` stands for. With the local files and ffmpeg in place the backend takes live jobs
all the same. Dry-run mode never runs it.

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

The [skill](../../examples/skills/music-generation/SKILL.md) tells the assistant how to write both texts.
Before it writes them, it lets the user choose genre, voice, instruments, mood, length and topic from a list.

ComfyUI starts for one job and saves a FLAC recording in private staging. ffmpeg converts it
to a 48 kHz stereo WAV. Rondo checks the WAV and reports its measured duration. Only
`audio.wav` and the job manifest are published.

## Memory and time

The default budget is 13,500 MiB VRAM and 10,000 MiB RAM. That is a reserve: the peak of a song has
not been measured.

What needs a lot at once is the last step, in which the decoder turns the result into sound. On the
RX 9070 XT it asked for 12.25 GiB without tiles and for 6.12 GiB with `tile_size=64`, and ran out of
memory both times. So the backend uses `VAEDecodeAudioTiled` with `tile_size=32`, the smallest that
ComfyUI accepts, and `overlap=16`. How much this step needs depends on the tile and
[not on the length of the song](music-ace-music-flash.md#vaedecodeaudio-vs-vaedecodeaudiotiled). If it
runs out of memory, a shorter song does not help, but closing other programs that use the card does.

`job_timeout_s = 1800` leaves room for longer songs and slower cards. The default is 900 seconds.

The official `acemusic` 0.4.4 package with vLLM may be another way for a card on which this does not fit.
Nobody has tried it here, and Rondo does not switch to it.

## What was not tried

- Cancelling a real song. With stand-ins for ComfyUI and ffmpeg the tests cancel a job, let its time run
  out and stop the orchestrator, while the song is made and while it is converted. No process is left each
  time, and the LLM comes back.
- Songs of more than 180 s, instrumental tracks, and any other card.

## Licence

The music comes from [ACE Music](https://acemusic.ai) v1 Flash. Its code is under Apache 2.0, the weights are
under the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
Read on 2026-12-31, and only the text itself counts:

- Commercial use is permitted. Whoever has more than USD 500,000 of revenue in twelve months has to tell
  `support@acemusic.ai` within 30 days, and needs a separate licence after 90.
- A service whose main purpose is generating music needs a separate licence, whatever the revenue. Music
  that an assistant makes along with other things does not.
- A product that uses the model and is made available to others has to show the text "ACE Music" with a link
  to https://acemusic.ai. Rondo does so here, in its README and in `ai-orchestrator --help`. Recordings do
  not have to.
