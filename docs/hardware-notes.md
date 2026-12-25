# The computer behind the numbers

Everything that this repository calls *measured* or *seen* comes from this one computer, on 2026-12-25. Clocks, voltages,
fans and power limits were the defaults of the driver, and nothing was changed for the measurements.

| | |
| --- | --- |
| CPU, RAM | Core i7-11700K, 8 cores and 16 threads; 32 GB of RAM |
| GPU | Radeon RX 9070 XT (gfx1201), 16,304 MiB of VRAM |
| System | CachyOS, kernel 7.3.9, Python 3.14.10, ROCm 10.2 |
| LLM | Strata 0.1.90 with Muse-Glimmer 1.5 30B (IQ3_XXS) and 131,072 tokens of context. Image encoder on the processor |
| Pictures | ComfyUI v0.50.0, PyTorch 2.15.0+rocm10.2.0, FLUX.2 [klein] 4B |
| Clients | OpenCode 2.6.7, T3 Code 0.1.13 |

## Graphics memory

| | |
| --- | --- |
| The LLM engine | 14,987 MiB |
| The desktop | about 250 MiB |
| Free with the LLM | about 1,070 MiB |
| Free without it | 16,055 MiB |

The last number was the same after each of the 75 jobs that had the card for themselves on that day, so neither the driver
nor the models leave anything behind. `rocm-smi` names the same numbers as the files of the driver that the orchestrator reads.

The engine does not need all of what it takes. Its log names 2.21 GiB for weights that it has packed differently
(`iq_repack`), and its program contains a message about giving them up when the KV cache needs the room. How little it
can live with has not been tried.

## At work

Two pictures and three chats within two minutes, sampled twice a second:

| | Power, mean / highest | Junction | Memory |
| --- | --- | --- | --- |
| The LLM reads two long conversations and answers, 26 s | 302 / 321 W | 91 °C | 80 °C |
| ComfyUI starts, 4 s | 14 / 21 W | falling | falling |
| ComfyUI loads its models and paints, 10 s | 98 / 374 W | 85 °C | 68 °C |
| The LLM is loaded, 5 to 20 s | 40 / 366 W | 79 °C | 60 °C |

The driver gives 110 °C as the limit for the junction and 108 °C for the memory. **What makes the fans turn is the LLM
that reads a long conversation, not the picture.**

## The LLM

- 47 loads took 3 to 25 s. Half of them took 3 s, because the file of the model was still in the page cache. After a
  picture it often is not, and then it takes 10 to 25 s.
- Answers of 100 tokens or more were written at 64 to 257 tokens/s, half of them faster than 131.
- Saving the state of a conversation (`/slots`) is not supported for this model, so an unload loses the KV cache.
