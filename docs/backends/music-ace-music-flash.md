# Music with ComfyUI and ACE Music v1 Flash

> **Status: researched, not yet tried on the GPU.** All node schemas, DynamicCombo serialization,
> history output shapes, VAE chunking, tokenizer behavior, checkpoint structure, and FLAC→WAV
> conversion were verified locally against ComfyUI `v0.50.0` source code and the installed
> checkpoint without running a GPU job. Live GPU runtime, peak VRAM, and Hungarian vocal quality
> remain **UNVERIFIED** until the first trial run.

This document specifies how to integrate **ACE Music v1 Flash** into the Rondo local AI
orchestrator (`/home/nmmiklos/.t3/projects/orchestrator-setup`) as a ComfyUI-backed `music.generate`
backend following the per-job process pattern in
[`src/local_ai_orchestrator/backends/comfyui.py`](../../src/local_ai_orchestrator/backends/comfyui.py).

---

## Verified facts

### Local environment and checkpoint

- **ComfyUI install:** `~/.local/share/local-ai-orchestrator/comfyui` (`v0.50.0`,
  `torch==2.15.0+rocm10.2.0`, `torchaudio==2.11.1+rocm10.2.0`, `av==19.1.0`,
  `comfy-kitchen==0.2.45`, `comfy-aimdo==0.6.2`, `transformers==5.27.1`, `tokenizers==0.23.3`,
  `PyYAML==6.0.5` — verified in
  `installed.txt` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/installed.txt`).
- **Hardware baseline (from [`docs/hardware-notes.md`](../../docs/hardware-notes.md)):**
  Radeon RX 9070 XT (`gfx1201`, 16,304 MiB VRAM; ~16,055 MiB free after Strata LLM unload,
  ~250 MiB desktop), Core i7-11700K, 32 GB system RAM, CachyOS, ROCm 10.2.
- **Native HIP kernels for `gfx1201`:** `comfy-kitchen==0.2.45` ships a compiled HIP extension
  (`backends/hip/_C.abi3.so`) with `gfx1201` listed under `"wmma_gfx12"` in
  `architectures.json` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/venv/lib/python3.13/site-packages/comfy_kitchen/backends/hip/architectures.json`)
  and exports `int8_linear`, `dequantize_int8_convrot_weight_dtype`, `gated_delta_decode_deferred`,
  and `sage_int8_attend`
  (`comfy_kitchen/backends/hip/__init__.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/venv/lib/python3.13/site-packages/comfy_kitchen/backends/hip/__init__.py`).
- **Checkpoint on disk:**
  `ace_music_v1_flash_int8_convrot.safetensors` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors`)
  (`6,916,029,163` bytes / `6,595.64 MiB`), from
  [Hugging Face: Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash).
  - Official template SHA-256: `488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f`
    (from `/tmp/opencode/audio_ace_music_flash.json`; on-disk hash check deferred to trial checklist).
  - All 600 `.comfy_quant` linear layers use
    `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`.
  - Component tensor sizes read directly from the safetensors header:

| Component | On-disk size (MiB) | Dominant dtypes | Role |
| --- | ---: | --- | --- |
| `text_encoders.lm` (`FlashLM`) | 2,514.55 | 1,308 I8 + 1,204 BF16 | Looped Qwen3.5-2B LM (24 layers, 32 visits at `loop_depth=2`, vocab 280,845) |
| `text_encoders.prompt_encoder` | 962.61 | 474 I8 + 487 BF16 | Qwen3.5-0.8B caption encoder (max 512 tokens) |
| `text_encoders.lyrics_encoder` | 962.61 | 474 I8 + 487 BF16 | Qwen3.5-0.8B lyrics encoder (max 2,048 tokens) |
| Embedded tokenizer JSONs (`lm` + `dit`) | 37.09 | U8 | BPE tokenizers bundled in checkpoint |
| `model.diffusion_model` (`AceMusicFlashDiT`) | 1,427.66 | 1,308 I8 + 113 BF16 | 24-layer Qwen3.5 + RefinerBlock flow-matching DiT |
| `vae` (`AceMusicFlashDecoder`) | 690.78 | 691 F32 (`working_dtypes`: FP16/FP32) | Decode-only 48 kHz stereo spectral VAE (`downscale_ratio=1920`, 25 latent frames/s) |
| **Total tensors** | **6,595.30** | | Single all-in-one checkpoint loaded by `CheckpointLoaderSimple` |

### ComfyUI source and template

- **Official workflow template:**
  [`audio_ace_music_flash.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/audio_ace_music_flash.json)
  (local copy inspected at `/tmp/opencode/audio_ace_music_flash.json` (`file:///tmp/opencode/audio_ace_music_flash.json`).
- **Authoritative local ComfyUI source files:**
  - ACE nodes: `comfy_extras/nodes_ace.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_extras/nodes_ace.py`)
  - Audio decode/save nodes: `comfy_extras/nodes_audio.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_extras/nodes_audio.py`)
  - LM / text encoder / tokenizer: `comfy/text_encoders/ace_music_flash.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/text_encoders/ace_music_flash.py`) and `comfy/text_encoders/qwen35.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/text_encoders/qwen35.py`)
  - DiT & spectral VAE decoder: `comfy/ldm/ace/music_flash.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/ldm/ace/music_flash.py`), `comfy/ldm/ace/music_flash_decoder.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/ldm/ace/music_flash_decoder.py`), `comfy/sd.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/sd.pyL583`)
  - V3 `DynamicCombo` expansion & nesting: `comfy_api/latest/_io.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_api/latest/_io.pyL1290`) and `comfy_api/latest/_io.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_api/latest/_io.pyL2145`)
  - Validation, execution, and `/api/history`: `execution.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/execution.pyL310`), `comfy_api/latest/_ui.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_api/latest/_ui.pyL62`), `comfy_api/latest/_ui.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_api/latest/_ui.pyL385`), `server.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/server.pyL1166`)
- **Rondo integration points:**
  - Existing ComfyUI backend pattern: [`src/local_ai_orchestrator/backends/comfyui.py`](../../src/local_ai_orchestrator/backends/comfyui.py)
  - Planned music stub: [`src/local_ai_orchestrator/backends/planned.py`](../../src/local_ai_orchestrator/backends/planned.py) (`kind = "music"`, `Capability.MUSIC_GENERATE`)
  - Parameters: [`src/local_ai_orchestrator/capabilities.py`](../../src/local_ai_orchestrator/capabilities.py) (`MusicGenerate`: `prompt`, `duration_s` 1..300 default 30, `seed`)
  - Artifact validation: [`src/local_ai_orchestrator/artifacts.py`](../../src/local_ai_orchestrator/artifacts.py) accepts only `image/png` and `audio/wav` (via Python's stdlib `wave` module, uncompressed integer PCM only).
  - Default limits/timeouts: [`src/local_ai_orchestrator/config.py`](../../src/local_ai_orchestrator/config.py) (`max_artifact_mib = 512`, `timeouts.job_s = 900`, `timeouts.backend_start_s = 180`, `gpu.safety_margin_mib = 512`).
- **Audio tools on host:** `/usr/bin/ffmpeg` (`n9.1`, with `flac` decoder and `pcm_s16le`/`pcm_s24le` encoders), `/usr/bin/ffprobe`, and `/usr/bin/flac` are installed. `sox` is not installed.

---

## API prompt

### Critical V3 `DynamicCombo` serialization rule (verified against `execution.validate_prompt`)

ComfyUI V3 nodes using `IO.DynamicCombo.Input` (`plan_mode` on `AceMusicFlashGenerateABC` and
`TextEncodeAceMusicFlash`; `format` on `SaveAudioAdvanced`) **MUST be serialized as flat keys with
dot-separated sub-keys in `/api/prompt` JSON — NOT as nested dicts.**

Tracing `comfy_api/latest/_io.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_api/latest/_io.pyL1288`)
and `execution.py` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/execution.pyL298`):

1. `DynamicCombo._expand_schema_for_dynamic` checks `key = live_inputs[finalized_id]` against each
   `option["key"]` string (e.g. `"generate"`, `"use supplied plan"`, `"flac"`).
2. Sub-inputs of the selected option are registered under flat dotted keys (`"plan_mode.plan"`,
   `"plan_mode.plan_temperature"`, `"format.quality"`).
3. Right before calling `execute()`, `_io.build_nested_inputs()` reconstructs the nested Python
   `dict` expected by `flash_plan_text(plan_mode, widgets)` and `SaveAudioAdvanced.execute(format=...)`.

**Verified failure modes if nested dicts are sent by mistake** (reproduced directly via ComfyUI's
`_io.get_finalized_class_inputs` + `_io.build_nested_inputs` on CPU):

- Sending `"format": {"format": "flac"}` on `SaveAudioAdvanced` passes `validate_prompt` silently,
  then `get_input_data()` **drops `"format"` completely** (since `SaveAudioAdvanced` has
  `ACCEPT_ALL_INPUTS=False` and no option matched), crashing `execute()` at runtime with
  `TypeError: missing 1 required positional argument: 'format'`.
- Sending `"plan_mode": {"plan_mode": "use supplied plan", "plan": ["abc", 1]}` on
  `TextEncodeAceMusicFlash` prevents ComfyUI's top-level link resolver (`is_link(input_data)` in
  `execution.py:181`) from resolving `["abc", 1]`; `execute()` receives the raw list `["abc", 1]`
  instead of the YAML string.

### Required inputs that are easy to miss

Validated against ComfyUI's `execution.validate_prompt()` on CPU:

- `AceMusicFlashGenerateABC` requires **`max_abc_tokens`** (default `8192`, `advanced=True` but
  **not** `optional=True`). Omitting it fails `/api/prompt` validation with `required_input_missing`.
- `TextEncodeAceMusicFlash` requires **`use_abc`** (default `False`, `advanced=True` but **not**
  `optional=True`). Keep `use_abc: false` when wiring `abc` and `plan_mode.plan` from
  `AceMusicFlashGenerateABC` (because `tokenize_with_weights` computes
  `use_abc = use_abc or bool(abc.strip())` in `ace_music_flash.py:61`).
- `SaveAudioAdvanced` requires `audio`, `filename_prefix`, and `format` (plus `format.quality` when
  `format` is `"mp3"` or `"opus"`; no sub-key when `format` is `"flac"`).

### Sampler choice: `KSampler` vs `SampleAceMusicFlash`

- **Use `KSampler` + `EmptyAceMusicFlashLatentAudio` + `ConditioningZeroOut`**, matching the
  official template (`steps: 15`, `cfg: 1.0`, `sampler_name: "ab3"`, `scheduler: "simple"`,
  `denoise: 1.0`).
- **Avoid `SampleAceMusicFlash`**: it is marked `is_deprecated=True` in
  `nodes_ace.py:239` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_extras/nodes_ace.py`),
  hardcodes `batch_size=1` and `scheduler="simple"`, and is not used by the official template.
- With `cfg: 1.0`, ComfyUI's `sampling_function`
  (`comfy/samplers.py:621` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/samplers.py`)
  skips evaluating `uncond` (`uncond_ = None`), so `ConditioningZeroOut` satisfies `KSampler`'s
  required `negative` input at zero extra DiT compute cost.

### Complete `/api/prompt` example JSON

The payload below was verified with ComfyUI v0.50.0 `execution.validate_prompt()` (`valid=True`,
`good_outputs=['save']`, `node_errors={}`). Node names follow Rondo's `Workflow` helper style from
`backends/comfyui.py` (UI-only `Primitive*`, `SeedNode`, and `MarkdownNote` nodes from the graph
template are inlined).

```json
{
  "prompt": {
    "ckpt": {
      "class_type": "CheckpointLoaderSimple",
      "inputs": {
        "ckpt_name": "ace_music_v1_flash_int8_convrot.safetensors"
      }
    },
    "abc": {
      "class_type": "AceMusicFlashGenerateABC",
      "inputs": {
        "clip": ["ckpt", 1],
        "caption": "Acoustic indie folk ballad, 92 BPM, 4/4, D minor, Hungarian-language vocals. Warm male baritone lead with gentle fingerpicked acoustic guitar, upright bass, soft brushed snare, and subtle cello pads in the chorus. Intimate modern acoustic mix.",
        "lyrics": "[Intro]\n(acoustic guitar)\n\n[Verse 1]\nŐszi szél fúj a Duna fölött,\nFények úsznak a víz tükrén.\n\n[Chorus]\nMaradj még egy kicsit velem,\nAmíg elalszik a város.",
        "duration": 60.0,
        "seed": 42,
        "max_abc_tokens": 8192,
        "plan_mode": "generate",
        "plan_mode.plan_temperature": 1.0,
        "plan_mode.plan_top_k": 30,
        "plan_mode.plan_top_p": 0.9,
        "plan_mode.plan_repetition_penalty": 1.0,
        "plan_mode.plan_penalty_window": 0,
        "abc_temperature": 0.7,
        "abc_top_k": 30,
        "abc_top_p": 0.9,
        "abc_repetition_penalty": 1.005,
        "abc_penalty_window": 100,
        "loop_depth": 2
      }
    },
    "encode": {
      "class_type": "TextEncodeAceMusicFlash",
      "inputs": {
        "clip": ["ckpt", 1],
        "caption": "Acoustic indie folk ballad, 92 BPM, 4/4, D minor, Hungarian-language vocals. Warm male baritone lead with gentle fingerpicked acoustic guitar, upright bass, soft brushed snare, and subtle cello pads in the chorus. Intimate modern acoustic mix.",
        "lyrics": "[Intro]\n(acoustic guitar)\n\n[Verse 1]\nŐszi szél fúj a Duna fölött,\nFények úsznak a víz tükrén.\n\n[Chorus]\nMaradj még egy kicsit velem,\nAmíg elalszik a város.",
        "duration": 60.0,
        "seed": 42,
        "use_abc": false,
        "plan_mode": "use supplied plan",
        "plan_mode.plan": ["abc", 1],
        "abc": ["abc", 0],
        "music_temperature": 1.0,
        "music_top_k": 100,
        "music_top_p": 0.95,
        "music_repetition_penalty": 1.2,
        "music_penalty_window": 50,
        "abc_temperature": 0.7,
        "abc_top_k": 30,
        "abc_top_p": 0.9,
        "abc_repetition_penalty": 1.005,
        "abc_penalty_window": 100,
        "loop_depth": 2
      }
    },
    "negative": {
      "class_type": "ConditioningZeroOut",
      "inputs": {
        "conditioning": ["encode", 0]
      }
    },
    "latent": {
      "class_type": "EmptyAceMusicFlashLatentAudio",
      "inputs": {
        "seconds": ["encode", 1],
        "batch_size": 1
      }
    },
    "sample": {
      "class_type": "KSampler",
      "inputs": {
        "model": ["ckpt", 0],
        "seed": 42,
        "steps": 15,
        "cfg": 1.0,
        "sampler_name": "ab3",
        "scheduler": "simple",
        "positive": ["encode", 0],
        "negative": ["negative", 0],
        "latent_image": ["latent", 0],
        "denoise": 1.0
      }
    },
    "decode": {
      "class_type": "VAEDecodeAudio",
      "inputs": {
        "samples": ["sample", 0],
        "vae": ["ckpt", 2]
      }
    },
    "save": {
      "class_type": "SaveAudioAdvanced",
      "inputs": {
        "audio": ["decode", 0],
        "filename_prefix": "music",
        "format": "flac"
      }
    }
  }
}
```

**Notes on optional variations (also verified with `execution.validate_prompt()`):**

- **Omitting optional sampling defaults:** All `plan_mode.plan_*`, `abc_*`, `music_*`, and
  `loop_depth` keys are optional and fall back to `SAMPLING_DEFAULTS` in
  `ace_music_flash.py:37-41` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/text_encoders/ace_music_flash.pyL41`)
  and `loop_depth=2`. Passing them explicitly keeps the API request pinned against upstream
  default changes.
- **No-ABC fast mode:** To skip score generation (e.g. for ambient/SFX or if timeouts are tight),
  omit the `"abc"` node entirely and set `"encode"` to `"use_abc": false, "plan_mode": "generate"`
  (and omit `"plan_mode.plan"` and `"abc"`). Note: never set `plan_mode: "generate"` while
  `"plan_mode.plan"` is wired — `flash_plan_text` ignores the wire when `plan_mode == "generate"`.
- **Save format:** The official UI template defaults `SaveAudioAdvanced` to `format: "mp3"`,
  `format.quality: "V0"`. Rondo should use `format: "flac"` (lossless) so the WAV conversion avoids
  a lossy generation step, and `filename_prefix: "music"` (no subdirectory) so the file lands
  directly in `run.staging_dir`.

### `/api/history/<prompt_id>` output shape for `SaveAudioAdvanced`

Verified from `nodes_audio.py:290-296`, `comfy_api/latest/_ui.py:24-62, 260-385`,
`execution.py:362-415, 594-605, 933-941, 1466-1486`, `folder_paths.py:529-574`,
`comfy_execution/media_enrichment.py:52-94`, and `app/assets/services/media_metadata.py:10-22`:

```json
{
  "<prompt_id>": {
    "prompt": [0, "<prompt_id>", { "...": "..." }, {}, ["save"]],
    "outputs": {
      "save": {
        "audio": [
          {
            "filename": "music_00001.flac",
            "subfolder": "",
            "type": "output"
          }
        ]
      }
    },
    "status": {
      "status_str": "success",
      "completed": true,
      "messages": [
        ["execution_start", { "prompt_id": "<prompt_id>", "timestamp": 0 }],
        ["execution_cached", { "nodes": [], "prompt_id": "<prompt_id>", "timestamp": 0 }],
        ["execution_success", { "prompt_id": "<prompt_id>", "timestamp": 0 }]
      ]
    },
    "meta": {
      "save": {
        "node_id": "save",
        "display_node": "save",
        "parent_node": null,
        "real_node_id": "save"
      }
    }
  }
}
```

Key differences from `SaveImage` in `backends/comfyui.py`:

1. **List key is `"audio"`**, not `"images"` (`SavedAudios.as_dict()` in `_ui.py:60-61`).
2. **No trailing underscore in the filename:** `AudioSaveHelper.save_audio` (`_ui.py:290`) formats
   `f"{filename_with_batch_num}_{counter:05}.{format}"` → `music_00001.flac` (whereas `SaveImage`
   formats `image_00001_.png`). Validate with `re.compile(r"music_\d+\.flac")`.
3. **Subfolder handling:** With `filename_prefix="music"`, `folder_paths.get_save_image_path` sets
   `subfolder=""` and writes `<staging>/music_00001.flac`. If a prefix with a directory such as
   `"audio/ace_music_flash"` is used instead, `subfolder` becomes `"audio"`, `filename` becomes
   `"ace_music_flash_00001.flac"`, and the file path is `run.staging_dir / subfolder / filename`.
   Using flat `"music"` and matching `"subfolder": ""` keeps containment validation identical to
   `backends/comfyui.py`.
4. **Enrichment:** `extract_media_metadata` returns `None` for `audio/*` MIME types in ComfyUI
   v0.50.0, and `--disable-assets` skips asset IDs, so no extra keys are added today. Python `match`
   dict patterns (`{"filename": str(name), "subfolder": "", "type": "output"}`) ignore any future
   extra keys safely.
5. **Actual duration:** `TextEncodeAceMusicFlash`'s `seconds` output is a graph value, not a UI
   output, so it does not appear in `/api/history`. Rondo's `artifacts.py:_check_wav` computes exact
   `duration_s = round(frames / rate, 3)` on the converted WAV automatically.

---

## Parameter mapping

### Current `MusicGenerate` → ACE Music v1 Flash

| Rondo `MusicGenerate` field | Current schema (`capabilities.py`) | Workflow target | Notes |
| --- | --- | --- | --- |
| `prompt` | `Prompt` (`str`, 1..4000 chars, stripped) | `abc.caption` and `encode.caption` | Musical description (genre, BPM, meter, key, instruments, vocal timbre/language, arrangement, mix). Must not be empty. |
| `duration_s` | `float` (`1..300`, default `30`) | `abc.duration` and `encode.duration` | **Maximum duration ceiling** in seconds (model supports `0.08..600`). `encode` emits actual length on output slot 1 (`seconds = len(audio_codes) / 25`), wired into `EmptyAceMusicFlashLatentAudio.seconds`. Song may finish earlier. |
| `seed` | `int \| None` (`0..2**32 - 1`; settled by `parse_params`) | `abc.seed`, `encode.seed`, `sample.seed` | Matches template `SeedNode` wiring. Internally `encode` uses `seed` for plan/ABC and `seed + 1` for music tokens (`ace_music_flash.py:317`). |
| *(missing today)* | — | `abc.lyrics` and `encode.lyrics` | Pass `""` until `lyrics` is added; `tokenize_with_weights` turns empty or tag-only lyrics into `"[Instrumental]"` and sets DiT language to `"zxx"`. |

### Proposed minimal interface addition (`lyrics`)

Specification only (do not implement yet):

1. In `src/local_ai_orchestrator/capabilities.py`, add one optional field to `MusicGenerate`:
   ```python
   class MusicGenerate(Params):
       prompt: Prompt = Field(
           description="Musical style, genre, tempo, key, instruments, vocal style/language, and production."
       )
       lyrics: str | None = Field(
           None,
           max_length=4000,
           description="Optional song lyrics with section tags like [Verse] and [Chorus] on their own lines. Leave out or empty for instrumental.",
       )
       duration_s: float = Field(30, ge=1, le=300)
       seed: Seed = None
   ```
   Keep `duration_s` capped at `le=300` for now (fits the 60–180 s target, keeps WAV ≤ 55 MiB, and
   keeps single-job latency within `job_timeout_s = 1800`).
2. **4,096-character prompt budget (verified in `ace_music_flash.py:65`):**
   ComfyUI constructs:
   ```python
   user = f"# Caption\n{text.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
   ```
   Because ComfyUI **silently slices** at 4,096 characters — and the fixed wrapper
   `"# Caption\n\n\n# Lyric\n\n"` consumes **21 characters** (plus `"[Instrumental]"` = 14 chars when
   lyrics are empty) — the ACE Music Flash backend should reject oversized combined inputs upfront in
   `requirements()` with `ErrorCode.INVALID_REQUEST` rather than letting ComfyUI silently truncate
   lyrics:
   - Require `len(caption) + len(normalized_lyrics) <= 4075` (exact fit for the 21-char wrapper; or
     conservatively `<= 4000` with a clear hint saying `prompt + lyrics must be at most 4000 characters`).
   - Also be aware of downstream DiT token caps in `ace_music_flash.py:338-341`: `prompt_encoder`
     truncates at **512 tokens** and `lyrics_encoder` truncates at **2,048 tokens**.
3. **Do not expose** `plan` YAML, `use_abc`, `steps`, or sampling hyperparameters on `MusicGenerate`
   yet; keep capability params backend-agnostic and put model-specific knobs in backend `Options`
   only if trials show a need.

---

## Hungarian

### Verified from local checkpoint and source

- **Tokenizers handle Hungarian losslessly:** Tested directly on both embedded BPE tokenizers in
  `ace_music_v1_flash_int8_convrot.safetensors` (`ace_lm_tokenizer_json`, vocab 280,845;
  `ace_dit_tokenizer_json`, vocab 248,070) using all 18 Hungarian accented letters
  (`áéíóöőúüűÁÉÍÓÖŐÚÜŰ`) and a sample Hungarian verse/chorus (`Őszi szél fúj a Duna fölött,
  árvíztűrő tükörfúrógép, éjszakai fényűző álom.`):
  - `roundtrip_exact = True` on both tokenizers, **0 `<unk>` tokens**.
  - Typical Hungarian words split cleanly into 2–4 BPE tokens (`Budapest`: 2, `Magyarország`: 3,
    `szerelem`: 3, `éjszaka`: 4, `fényűző`: 4).
- **How language propagates into the DiT (`ace_music_flash.py:321-334`):**
  1. `AceMusicFlashTextEncoder._plan()` generates (or parses) a YAML `<think>` plan containing
     fields such as `bpm`, `keyscale`, `timesignature`, `language`, `duration`, and `caption`.
  2. `encode_token_weights()` reads `meta.get("language")` and formats the lyrics encoder input as:
     `# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n`.
  3. **Fallback pitfall verified in source (`ace_music_flash.py:323-324`):** if `lyrics` has words
     and `meta.get("language")` is missing or any of `("", "unknown", "und", "zxx", "none", "null",
     "n/a")`, ComfyUI **silently overwrites `language = "en"`**.
- **How to request Hungarian vocals:**
  1. **Caption:** Write the musical description in English and explicitly include
     **"Hungarian-language vocals"** (matching the official template's `"Japanese-language vocals"`
     and MarkdownNote instruction: *"Name the language if the lyrics aren't English"*).
  2. **Lyrics:** Write the lyrics in Hungarian with standard English bracketed section headers on
     their own lines (`[Intro]`, `[Verse 1]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]`).
  3. **Optional fallback if planner misdetects language:** Setting
     `"plan_mode": "use supplied plan"` and `"plan_mode.plan": "language: hu\n"` on
     `AceMusicFlashGenerateABC` deterministically pins `meta["language"] = "hu"` (verified against
     `execution.validate_prompt()` and `ace_music_flash.py:293-299`). Trade-off: supplying a manual
     plan skips LLM generation of `bpm`, `keyscale`, and `timesignature`, so only use a supplied
     plan if the trial shows `"plan_mode": "generate"` fails to emit `language: hu` (or include
     explicit `bpm`, `keyscale`, `timesignature` in the supplied YAML).

### Reported externally / UNVERIFIED

- **Official 30-language list:** Secondary web sources report Hungarian (`hu`) is one of the 30
  supported languages of ACE Music v1 Flash. Not verified against a local model card file.
- **Hungarian singing quality (UNVERIFIED):** Pronunciation accuracy, Hungarian first-syllable
  stress, long vs. short vowels (`ö/ő`, `ü/ű`, `a/á`, `e/é`), and whether `"plan_mode": "generate"`
  reliably outputs `language: hu` must be verified in the live trial.

---

## VRAM and timeouts

### `VAEDecodeAudio` vs `VAEDecodeAudioTiled`

Verified directly from `music_flash_decoder.py:77-90` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/ldm/ace/music_flash_decoder.pyL90`),
`comfy/sd.py:571-583, 1336-1580` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy/sd.pyL583`),
and `nodes_audio.py:100-185` (`file:///home/nmmiklos/.local/share/local-ai-orchestrator/comfyui/app/comfy_extras/nodes_audio.pyL185`):

- **`AceMusicFlashDecoder.decode(z)` already chunks internally** in fixed **128-frame (5.12 s)**
  windows with stride 96 frames (3.84 s), keeping only the interior non-edge samples (overlap-discard
  with 16-frame margins, no linear waveform crossfading).
- `comfy/sd.py:579` caps `memory_used_decode` at `min(128, shape[-1]) * 4 * 2048 * 512 * dtype_size`
  = **1.0 GiB (FP16) / 2.0 GiB (FP32)** independent of song duration. Only the output waveform grows
  linearly with duration (~0.73 MiB/s stereo FP32 → ~132 MiB peak during `torch.cat` for a 180 s
  song).
- **Consequence for `VAEDecodeAudioTiled`:**
  - Schema defaults (`tile_size=512, overlap=64`) give **zero VRAM savings** because each 512-frame
    tile is still internally chunked at 128 frames by `AceMusicFlashDecoder.decode()`, while adding
    an unnecessary outer time-domain linear crossfade in `comfy.utils.tiled_scale_multidim`.
  - Likewise, ComfyUI's built-in OOM fallback inside `VAE.decode()` (`comfy/sd.py:1464`) calls
    `decode_tiled_1d(tile_x=256, overlap=32)` — also >128 frames, so it does **not** reduce peak
    per-chunk activation memory.
  - **`tile_size=64, overlap=32`** *does* halve per-chunk activation memory inside `SpectralBlock`
    (64-frame chunks instead of 128; estimated `memory_used_decode` drops to 0.5 GiB FP16 / 1.0 GiB
    FP32), at the cost of outer time-domain linear crossfading across 32 latent frames (1.28 s)
    every 1.28 s.
- **Recommendation for 60–180 s trials on RX 9070 XT 16 GB:** Use **`VAEDecodeAudio`** first
  (matches official template, O(1) chunk memory, cleaner seams). Switch to
  **`VAEDecodeAudioTiled(tile_size=64, overlap=32)`** only if the VAE step OOMs during the trial.

### Runtime risks and stage dominance on RX 9070 XT (16 GB)

The **autoregressive LLM stages (`FlashLM`) dominate wall-clock time**, not the DiT or VAE:

1. **Plan stage:** up to 1,024 tokens (typically ~50–150 tokens; up to 5 retry attempts + one
   re-generation if the model's duration line does not match the requested ceiling).
2. **ABC score stage (`AceMusicFlashGenerateABC`):** up to `max_abc_tokens = 8,192` tokens.
3. **Music token stage (`TextEncodeAceMusicFlash`):** **25 tokens/second of audio** (`FRAMES_PER_SECOND = 25`),
   i.e., up to **1,500 tokens** (60 s), **4,500 tokens** (180 s), or **7,500 tokens** (300 s).
4. Each generated token executes **32 transformer layer visits** (`layers[:8] + layers[8:16]*2 + layers[16:]`:
   24 GatedDeltaNet + 8 full attention) plus an LM head projection (32,770 rows during `music`, full
   280,845-row embedding matrix during `plan`/`abc`).
5. **Memory footprint breakdown:**
   - All model weights combined are only **6.56 GiB** (`4.44 GiB` CLIP + `1.43 GiB` DiT + `0.69 GiB`
     VAE).
   - `FlashLM` caches are small: 24 GatedDeltaNet visits hold a constant **~24 MiB** FP32 recurrent
     state (`16 × 128 × 128 × 4 B` per visit), and 8 full-attention visits hold **16 KiB/token**
     BF16 KV cache (~70 MiB at 4,500 tokens for 60 s; ~148 MiB at 9,500 tokens for 180 s; max
     384 MiB at the 24,576-token position-table cap).
   - DiT runs 15 non-autoregressive steps with `cfg=1.0` (single conditional pass per step).
   - **Risk — eager decode without HIP graphs:** Passing `--disable-dynamic-vram` keeps
     `aimdo_enabled = False` (`main.py:323`, `cli_args.py:344`), and `--disable-cuda-graphs` forces
     `group = 1` in `FlashLM.init_decode_buffers()` (`ace_music_flash.py:91`). Both flags protect
     against known `gfx1201` issues (`#16878`, `#16222`), **but** running 2,000–12,000+ decode steps
     eagerly without graph capture can add substantial Python/HIP launch overhead.
   - **Risk — `comfy-kitchen` HIP ConvRot INT8 / DeltaNet kernels:** Although `gfx1201` binaries are
     bundled in `comfy-kitchen==0.2.45`, their runtime correctness and speed on `torch==2.15.0+rocm10.2.0`
     with ACE Music Flash are **UNVERIFIED**.
   - **Risk — `/api/history` polling during model load:** `backends/comfyui.py` uses `_ANSWER_S = 30.0`
     s and continues polling on `loopback.Unreachable`. Keep that resilience in case loading the
     6.6 GiB checkpoint stalls the HTTP loop briefly.

### ComfyUI launch flags

Start with the exact flags already proven on this machine in
[`backends/comfyui.py`](../../src/local_ai_orchestrator/backends/comfyui.py):

- Fixed flags: `--disable-all-custom-nodes`, `--offline`, `--disable-auto-launch`,
  `--disable-assets`, `--disable-product-tips`, `--disable-metadata`,
  `--database-url=sqlite:///:memory:`, `--preview-method=none`, `--cache-none`,
  `--listen=127.0.0.1`, `--port=<free>`, `--models-directory=<root>/models`,
  `--user-directory=<root>/home`, `--{input,output,temp}-directory=<staging>`, and
  `HF_HUB_OFFLINE=1`.
- Default `memory_flags`: `--disable-dynamic-vram`, `--disable-cuda-graphs`, `--reserve-vram=1.0`.
- Only test dropping `--disable-cuda-graphs` (and/or `--disable-dynamic-vram`) in a second trial
  step if eager LLM decode is too slow; watch for `#16878` (hangs) and `#16222` (corrupted audio)
  on `gfx1201`.

### Timeout estimates and VRAM/RAM budgets (**UNVERIFIED** starting values)

The template MarkdownNote states *"Cost ≈ 15 s of compute per 31 s of audio"* (~0.5× real-time,
origin GPU unspecified). Accounting for checkpoint load (~5–15 s) and potential eager-decode
slowdown on ROCm without HIP graphs (roughly 15–80 tok/s estimated, **UNVERIFIED**):

| Target duration | Est. total LLM tokens (`plan`+`abc`+`music`) | Rough wall-clock estimate (**UNVERIFIED**) | Suggested timeout |
| --- | --- | --- | --- |
| 60 s | ~2,000–4,000 | measured 126.2 s | `job_timeout_s = 1800` |
| 180 s | ~5,500–10,000 | measured 325.8 s | `job_timeout_s = 1800` |

Suggested starting Rondo `Requirements` values (update to measured peaks after the real trial, per
`docs/adding-a-backend.md`):

- **`vram_mib = 13_500`** (measured after live trials; decode OOMs at 11,000) — supersedes the original 11,000 estimate matching `ComfyUiOptions.vram_mib` with Rondo's `safety_margin_mib = 512`,
  requires `11,512 MiB` free (comfortably below the `16,055 MiB` free after Strata unload, while
  giving ~4.5 GiB headroom over the 6.56 GiB total model weights for activations, KV cache, and
  ROCm allocator overhead).
- **`ram_mib = 10_000`** — covers loading the 6.6 GiB checkpoint plus Python/PyTorch/ComfyUI and
  `ffmpeg` buffers comfortably within 32 GB RAM (`min_available_ram_mib = 2048`).

### Fallback plan if ComfyUI OOMs or is too slow

1. **In-ComfyUI mitigations (try in order):**
   - If OOM occurs during VAE decode: swap `VAEDecodeAudio` → `VAEDecodeAudioTiled(tile_size=64, overlap=32)`.
   - If OOM occurs because `--disable-dynamic-vram` keeps CLIP + DiT co-resident: remove
     `--disable-dynamic-vram` (ComfyUI's `AceMusicFlashTextEncoder` and `AceMusicFlash` both
     implement `get_dynamic_vram__units()`).
   - If ABC generation blows the timeout: omit `AceMusicFlashGenerateABC` and run
     `TextEncodeAceMusicFlash` with `plan_mode="generate"`, `use_abc=False`.
2. **Alternative runtime (`acemusic` 0.4.4 + vLLM):**
   - If ComfyUI OOMs persistently or eager `FlashLM` decoding on ROCm is too slow for 180 s songs,
     fall back to the official `acemusic` (`0.4.4`) runtime backed by **vLLM** (supports INT8/INT4
     LM quantization, ROCm builds, and streaming audio generation).
   - **UNVERIFIED on this host:** ROCm 10.2 + `gfx1201` wheel compatibility for `vLLM` and
     `acemusic 0.4.4` has not been checked locally and would require a separate isolated environment
     and backend adapter rather than reusing Rondo's ComfyUI installation.

---

## Conversion

Rondo's [`artifacts.py`](../../src/local_ai_orchestrator/artifacts.py)
only accepts `audio/wav` validated by Python's stdlib `wave` module (uncompressed integer PCM only;
IEEE float WAV is rejected).

- **Verified ComfyUI FLAC format:** Reproducing `AudioSaveHelper.save_audio` (`comfy_api/latest/_ui.py:345-356`)
  with the installed `av==19.1.0` produced `codec_name="flac"`, `sample_fmt="s16"`,
  `bits_per_raw_sample="16"`, `sample_rate=48000`, `channels=2`.
- **Verified host binary:** `/usr/bin/ffmpeg` (`n9.1`) and `/usr/bin/ffprobe` are present.
- **Exact conversion command** (run with `argv` list and no shell — e.g. `SupervisedProcess` with
  `owner=run.job_id` or bounded `asyncio.create_subprocess_exec`, resolving `shutil.which("ffmpeg")`
  in `availability()`):

```sh
/usr/bin/ffmpeg -nostdin -hide_banner -loglevel error -y \
  -i <staging>/music_00001.flac \
  -map_metadata -1 \
  -c:a pcm_s16le -ar 48000 -ac 2 \
  <staging>/music.wav
```

- **Why `pcm_s16le`:** Because PyAV already writes 16-bit (`s16`) FLAC, `pcm_s16le` is **bit-exact
  lossless**, verified to pass Python's `wave.open()` (`_check_wav` in `artifacts.py`) with
  `sample_rate=48000`, `channels=2`, `sampwidth=2`, and keeps WAV size compact (~11.0 MiB/min:
  ~11 MiB for 60 s, ~33 MiB for 180 s, ~55 MiB for 300 s — well below `limits.max_artifact_mib = 512`).
  `-map_metadata -1` strips any container tags (consistent with `--disable-metadata`).
- **Draft expectation:** Return `Draft(staging / "music.wav", "audio/wav", {"sample_rate": 48000, "channels": 2})`
  and delete the intermediate `.flac` (or leave it in staging, which Rondo discards on publish).
- **If `ffmpeg` were absent on another host:** `/usr/bin/flac -d -s -f -o <out.wav> <in.flac>`
  (also installed on this host) or a pure-Python fallback using the ComfyUI venv's `av` (`PyAV`) +
  stdlib `wave` module.

---

## License

The ACE Music v1 Flash source code repository is licensed under **Apache 2.0**, whereas the model
weights (`ace_music_v1_flash_int8_convrot.safetensors`, converted from TimeDomain, Inc.'s ACE Music
v1 Flash) are governed by the separate **ACE Music v1 Flash Community License Agreement**. Under the
Community License (as reported from Hugging Face / upstream summaries; exact full legal text
**UNVERIFIED** locally — review directly on
[Hugging Face: Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)
before commercial release), commercial use such as generating music for games, videos, or internal
workflows is permitted up to **$500,000 USD annual gross revenue** (with written notice to
`support@acemusic.ai` if exceeded), public products require attribution to `acemusic.ai`, and
operating a standalone music-generation service or API for third parties requires a separate written
license regardless of revenue.

---

## Trial checklist for the manager

Before turning the backend from `UNTRIED`/`PLANNED` to `AVAILABLE` (per `docs/adding-a-backend.md`):

1. **Verify checkpoint integrity:** Confirm `sha256sum ~/.local/share/local-ai-orchestrator/comfyui/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors`
   matches `488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f`.
2. **Smoke test 1 (short 30 s instrumental, safe flags):** Launch ComfyUI with Rondo's standard
   flags (`--disable-dynamic-vram --disable-cuda-graphs --reserve-vram=1.0`), submit the API prompt
   with `duration=30.0`, `lyrics=""`, `format="flac"`. Confirm:
   - `/api/prompt` returns `200` and a UUID `prompt_id`.
   - `/api/history/<prompt_id>` contains `outputs.save.audio[0].filename` matching `music_\d+\.flac`.
   - Record wall-clock times per stage (startup, checkpoint load, `plan`, `abc`, `music`, `KSampler`,
     `VAEDecodeAudio`), peak VRAM (`rocm-smi` / sysfs), and peak host RAM.
   - Convert FLAC → WAV with the `ffmpeg` command and confirm `artifacts.py:_check_wav` accepts it
     at `48000 Hz`, 2 channels, non-silent audio.
3. **Smoke test 2 (60 s Hungarian vocal song):** Submit a Hungarian lyric sheet (`[Verse 1]`,
   `[Chorus]`) with `"Hungarian-language vocals"` in `caption` and `plan_mode="generate"`. Inspect
   ComfyUI logs / generated plan (if logged) and listen to the output WAV:
   - Confirm vocals are in intelligible Hungarian (check `ö/ő/ü/ű/á/é/í` pronunciation and stress).
   - If the planner misdetects the language (falls back to English), re-test with
     `plan_mode="use supplied plan"` + `plan_mode.plan="language: hu\n"` (plus explicit BPM/key/meter).
4. **Long-duration stress test (180 s Hungarian vocal song):** Measure total runtime, peak VRAM
   during LLM, DiT, and VAE decode, and confirm Strata LLM restores cleanly afterwards.
   - If `VAEDecodeAudio` OOMs, re-test with `VAEDecodeAudioTiled(tile_size=64, overlap=32)`.
   - If LLM decode exceeds ~600 s with `--disable-cuda-graphs`, run an A/B test without
     `--disable-cuda-graphs` (and optionally without `--disable-dynamic-vram`) and verify there are
     no hangs, audio artifacts, or leftover VRAM after process exit.
5. **Update contract & budgets:** Record measured peak VRAM/RAM into backend `Options` defaults,
   extend `tests/compat/comfyui/record.py` (or a music compat recorder) with the ACE Music Flash
   nodes, and set `job_timeout_s` based on the measured 180 s wall-clock time with ≥2× safety margin.
6. **Review full Community License text** on Hugging Face before using generated outputs in any
   commercial release.

---

## Uncertainties

All items below could **not** be verified without running a live GPU job or downloading external files:

1. **UNVERIFIED — Actual RX 9070 XT (`gfx1201`) wall-clock speed and token/s:** Eager `FlashLM`
   decoding with `--disable-dynamic-vram --disable-cuda-graphs` on `torch==2.15.0+rocm10.2.0` has
   never been timed; the 45–240 s (60 s) and 120–600 s (180 s) estimates are rough bounds.
2. **UNVERIFIED — Actual peak VRAM and host RAM:** Total model weights are verified at 6.56 GiB,
   and KV/DeltaNet caches + VAE chunks are bounded in source, but actual ROCm allocator behavior,
   whether ComfyUI offloads CLIP before DiT/VAE under `--disable-dynamic-vram`, and whether
   `VAEDecodeAudio` needs `VAEDecodeAudioTiled(64, 32)` are unmeasured.
3. **UNVERIFIED — `comfy-kitchen==0.2.45` HIP kernels on `gfx1201` + ROCm 10.2:** Native
   `wmma_gfx12` binaries exist for `convrot` INT8 and `gated_delta_decode_deferred`, but numeric
   correctness (no NaN/silence/noise) and driver stability on this card are untested.
4. **UNVERIFIED — Hungarian vocal quality and auto-language detection:** Both tokenizers round-trip
   Hungarian text cleanly, and external summaries list Hungarian among the 30 languages, but actual
   sung Hungarian intelligibility and whether `plan_mode="generate"` consistently emits
   `language: hu` (instead of triggering ComfyUI's `"en"` fallback) are untested.
5. **UNVERIFIED — On-disk checkpoint SHA-256:** File byte size (`6,916,029,163` B) and safetensors
   header/metadata match, but `sha256sum` over the full 6.9 GB file was not run.
6. **UNVERIFIED — Exact verbatim text of the Community License Agreement:** Summarized from web
   search results; the canonical license document was not fetched locally.
7. **UNVERIFIED — `acemusic` 0.4.4 + vLLM ROCm fallback viability on `gfx1201` / ROCm 10.2:**
   Not installed or tested on this host.
