# Update log

## 2026-12-31 — Music: the user chooses first, and corrections

### What changed

- **The skill asks first.** Before anything goes to the music generator, the
  assistant lets the user choose genre, voice, instruments, mood, length and
  topic from a list, with OpenCode's tool `question`. It leaves out what the user
  has already said. Not tried in a conversation yet.
- **The check for silence found too little.** It refused a recording of zeros,
  but not one in which every sample has the same other value, which is what
  broken numbers become. That cannot be heard either and is refused now.
- **Whole jobs are tested**, with stand-ins for ComfyUI and ffmpeg that are real
  processes: a good song, five ways to fail, and a job that is cancelled, runs
  out of time or loses its orchestrator, while the song is made and while it is
  converted. No process is left each time, and the LLM comes back. No real song
  was cancelled.
- The stand-in for ComfyUI holds itself to what the installed 0.50.0 says about
  its music nodes (`tests/compat/comfyui/record.py`).
- After running out of memory, the hint no longer recommends a shorter song. The
  length has hardly any part in it.
- `ai-orchestrator --help` and the README name ACE Music with its address, as the
  licence of the model asks.

### What was wrong in the documents

- 13,500 MiB was called measured. It is a reserve, and the peak of a song has
  not been measured.
- Commercial use was said to need a separate licence. It is permitted, with
  [limits](docs/backends/music.md#licence).
- The README still said that the first real trial was pending.
- The [research about the model](docs/backends/music-ace-music-flash.md)
  recommended decoder settings that had run out of memory in the trials.

## 2026-12-31 — Music: ACE Music V1 Flash

Music generation is implemented and live-tried on the RX 9070 XT, but the backend
still reports `untried` until a listener confirms the vocals by ear.

### What was added

- A `music` backend (`kind = "music"`, capability `music.generate`) in
  `src/local_ai_orchestrator/backends/music.py`, built on the shared ComfyUI
  backend. It loads `ace_music_v1_flash_int8_convrot.safetensors`, generates the
  plan with `AceMusicFlashGenerateABC`, encodes with `TextEncodeAceMusicFlash`,
  samples with KSampler (15 steps, `ab3`, `simple`, cfg 1.0), decodes with
  `VAEDecodeAudioTiled` (tile_size 32, overlap 16), and saves FLAC. `ffmpeg`
  converts the FLAC to a 48 kHz stereo WAV; Rondo validates the WAV and
  publishes only `audio.wav`.
- `MusicGenerate` gained `lyrics`. Prompt + lyrics are capped together at
  4,075 characters (the model truncates at 4,096 with a header); `duration_s`
  is 1–300 s, default 30.
- Default budget: 13,500 MiB VRAM, 10,000 MiB RAM, as a reserve.
  Recommended `job_timeout_s = 1800` (a 180 s song took 325.8 s).
- WAV validation now also rejects silent recordings.
- A `music-generation` skill (`examples/skills/music-generation/SKILL.md`,
  installed to `~/.agents/skills/music-generation/`) teaches correct use:
  English caption naming the vocal language, lyrics with `[Verse]`/`[Chorus]`
  tags, one call = one song, and waveform checks instead of claiming the
  Hungarian vocals were heard.

### Live trials (2026-12-31)

| Request | Result | Wall-clock |
| --- | --- | --- |
| 60 s Hungarian song | 54.96 s, 48 kHz stereo WAV, SHA-256 `f65aaee1516f5615bec67a08219e872514390eb123cf42c89050763a0e7e7eaa` | 126.2 s |
| 180 s Hungarian song | 179.72 s, 48 kHz stereo WAV, SHA-256 `8c402153f20364a0c5ab55a15464d3c090651edd08acbca575ad27d089ec9bb2` | 325.8 s |

Both WAVs were inspected by waveform only: peak 1.000, no silent seconds, and
no dips at the 0.64 s tile seams. Hungarian vocal intelligibility was not
judged from the waveform; it still needs a listen.

### Decode findings

- Untiled `VAEDecodeAudio` tried to allocate 12.25 GiB and ran out of memory.
- `VAEDecodeAudioTiled` 64/32 tried 6.12 GiB and ran out of memory.
- 32/32 failed with `range() arg 3 must not be zero` (overlap must be below
  tile_size).
- 32/16 succeeded.

### Not done

- Availability stays `UNTRIED` until someone listens to the Hungarian vocals.
- The weights have a licence of their own, the Community License Agreement. What
  it permits is in [music.md](docs/backends/music.md#licence).
- Fallback investigated separately if needed: official `acemusic` 0.4.4
  with vLLM, INT4 LM, 2 GiB KV cache, 0.5 GPU utilization.
