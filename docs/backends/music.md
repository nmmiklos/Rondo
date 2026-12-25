# Music and sound backend

> **Status: planned, not implemented, not tested.** No service or model has been chosen.

This is a placeholder on purpose. The interface exists, so that a backend can be added without
touching the core. The choice of the generator is up to the owner.

**For:** original soundtracks for games, ambient sound, background music, sound effects.

**Not for:** copies of existing recordings or soundtracks, imitations of named artists. The adapter
should pass on what the user wrote and must not fetch reference recordings from anywhere.

## What exists

| | |
| --- | --- |
| Capability | `music.generate` |
| Parameters | `prompt`, `duration_s` (1 to 300, default 30), `seed` |
| Output | WAV, checked by `artifacts.py` (readable, not empty, as long as its header says) |
| Class | `Music` in `backends/planned.py`; listed as planned, refuses to run |

## What has to be decided first

1. **Local model or online service.** A local model takes the GPU lease and unloads the LLM, like
   images do. An online service would send the prompt to somebody else. The orchestrator makes no such
   connection today, so that would need the owner's explicit consent, a key in a file of its own, and a
   section in [SECURITY.md](../../SECURITY.md).
2. **Licence** of the model and of what it produces. This matters for a published game.
3. **Seamless loops** for game audio. Few generators can make them, and it would add a parameter.
4. **Peak VRAM and duration.** Long pieces may need more than the 900 s that a job gets by default
   (`job_timeout_s` of the backend).

Then follow [adding-a-backend.md](../adding-a-backend.md). If sound effects and music turn out to need
different models, make them two backends for the same capability.
