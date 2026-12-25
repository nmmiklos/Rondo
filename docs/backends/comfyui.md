# Pictures with ComfyUI

> **Status: works.** Tried for real on 2026-12-25 with a Radeon RX 9070 XT (gfx1201, 16 GB), ComfyUI
> v0.50.0, PyTorch 2.15.0+rocm10.2.0 and FLUX.2 [klein] 4B. Numbers on this page were measured there unless it
> says otherwise.

| Capability | What it takes | What comes out |
| --- | --- | --- |
| `image.generate` | `prompt`, `width` and `height` (256 to 2048, multiples of 16), `seed`, `steps` | a PNG of exactly that size |
| `image.edit` | `prompt`, `input_image` (PNG, JPEG or WebP), `seed`, `steps` | a PNG with the proportions of the original and about one megapixel |

One model does both. A change is described in words ("Change the sails to deep blue. Keep everything else"). This
model cannot be told by a number how much to change, so a job with `strength` is refused instead of
ignoring it. There are no other workflows to choose from yet, so `workflow` is refused too.
How to write good prompts for it is in the two [skills](../../examples/skills).

## Installation

```sh
scripts/install-comfyui.sh
```

It downloads about 19 GB and needs 25 GB on the disk, and 30 GB while it unpacks the packages, all of it below
`~/.local/share/local-ai-orchestrator/comfyui`. Deleting that directory removes everything. There are
no system packages and no root. If it is interrupted, start it again, and it goes on where it stopped.

**It is made for gfx1201**, the chip of the Radeon RX 9070 series. PyTorch comes in a build for this chip only. Another
card needs another list of packages, and numbers for `vram_mib` that have been measured on it. The script has two choices
for that:

- `--nvidia` takes PyTorch for CUDA 13.2, with [a list of its own](../../scripts/comfyui-packages-nvidia.txt). **It has painted
  nothing yet.** It was installed once, on the computer with the AMD card. There ComfyUI starts with it on the processor, and
  has the same options and nodes. [docs/nvidia.md](../nvidia.md) is the way to a first picture.
- `--small` takes files of the same model that are half as large, for [smaller cards](#smaller-cards). The files themselves
  have painted here: fetched by hand, with the checksums that the script expects.

All versions are pinned in [the script](../../scripts/install-comfyui.sh) and in
[the list of Python packages](../../scripts/comfyui-packages.txt), which is what was installed on 2026-12-25. The
commit of ComfyUI and the checksums of the models are checked, the packages are not. pip accepts that list for the
installation it was taken from, and AMD's index has every version that has to come from there. A second
installation from nothing has not been made.

```toml
[[backends]]
name = "comfyui"
kind = "comfyui"
```

| Option | Default | |
| --- | --- | --- |
| `directory` | see above | Where the installer has put everything |
| `diffusion_model`, `text_encoder`, `vae` | the files of the installer | Names of other files in the same places below `models/`. Nothing but a name is taken |
| `memory_flags` | the last three of [the flags](#how-a-job-runs) | How ComfyUI handles memory, instead of these three. Only its switches for that are taken: [the list](../../src/local_ai_orchestrator/backends/comfyui.py) |
| `vram_mib` | 11000 | Has to be free before ComfyUI is started |
| `ram_mib` | 9000 | Same for the RAM. It used 8,870 MiB at most |

Only with the PyTorch for ROCm, which is what has painted here, the backend is `available`. With any other it is `untried`
and says which one it found: it can be used, but nobody has seen it work.

## What a job costs

| | Whole job | Start | Painting | Loading the LLM | Most VRAM in use |
| --- | --- | --- | --- | --- | --- |
| 1344 x 768, very first | 31.2 s | 4.6 s | 10.7 s | 15.6 s | 8,769 MiB |
| the same again | 17.9 s | 3.3 s | 9.5 s | 4.8 s | 13,302 MiB |
| 768 x 1344 | 23.2 s | 3.3 s | 9.5 s | 10.1 s | |
| 2048 x 2048 | 38.3 s | 3.4 s | 17.4 s | 17.2 s | 13,522 MiB |
| a change | 34.9 s | 3.9 s | 11.0 s | 19.8 s | 14,083 MiB |

- **Pictures that are asked for together** share one unload. Three of 1024 x 1024 took 45 to 49 s from the first
  request to the LLM being back (three tries). Each further picture adds 10 to 14 s, and a further change 16 s.
- The four steps of the model itself take 1.5 s. Most of "painting" is loading the text encoder and the model.
- ComfyUI takes more memory if more is free. With 4 GiB held by another program it got along with 9,638 MiB for
  2048 x 2048 and 9,307 MiB for a change, and the pictures were the same bit for bit. That is why 11,000 MiB
  are asked for and not the 14 GB from the table.
- The same prompt, size and seed give the same picture, bit for bit.
- How long the LLM takes depends on whether its file is still in the page cache, see
  [the hardware notes](../hardware-notes.md).

## Smaller cards

> **Simulated.** No smaller card was there. On 2026-12-25 another program held a part of the memory of the RX 9070 XT while
> Rondo painted next to it: 93 jobs, each in a ComfyUI of its own, and the LLM came back after every one of them. That shows
> how ComfyUI gets along with little memory. It does not show a slower card, PyTorch for CUDA, a card that has to unpack fp8
> and fp4 before it calculates, the memory that Windows lends to a card, or the limits of WSL2. ComfyUI also still read
> 16,304 MiB as the size of the card.

"Free" is what PyTorch saw when ComfyUI started. The times are for painting alone, as above. "RAM" is by how much the free
RAM of the computer fell at most.

**Today's files** (16.1 GB) with the usual options:

| Free VRAM | 1024 x 1024 | 1344 x 768 | 2048 x 2048 | A change | Most VRAM of ComfyUI | RAM |
| --- | --- | --- | --- | --- | --- | --- |
| 16,228 MiB | 9.5 s | 8.3 s | 16.8 s | 11.5 s | 13,833 MiB | 8,791 MiB |
| 12,212 MiB | 8.1 s | 8.6 s | 16.6 s | 11.7 s | 10,838 MiB | 9,152 MiB |
| 8,116 MiB | 11.5 s | 21.3 s | 20.1 s | 12.1 s | 7,683 MiB | 10,318 MiB |
| 4,020 MiB | 16.8 s | 29.3 s | 23.8 s ¹ | 27.8 s | 3,866 MiB | 14,143 MiB |
| 3,300 MiB | 12.5 s ² | | 23.6 s ¹ | 35.6 s ² | 3,238 MiB | 15,587 MiB |

**The small files** (8.3 GB) need nothing but their names, `diffusion_model = "flux-2-klein-4b-fp8.safetensors"` and
`text_encoder = "qwen_3_4b_fp4_flux2.safetensors"`:

| Free VRAM | 1024 x 1024 | 1344 x 768 | 2048 x 2048 | A change | Most VRAM of ComfyUI | RAM |
| --- | --- | --- | --- | --- | --- | --- |
| 16,228 MiB | 8.2 s | 6.9 s | 13.7 s | 8.3 s | 9,839 MiB | 4,935 MiB |
| 12,212 MiB | 6.0 s | 5.8 s | 13.1 s | 7.3 s | 9,723 MiB | 5,703 MiB |
| 8,116 MiB | 5.6 s | 5.6 s | 13.2 s | 7.5 s | 7,554 MiB | 6,256 MiB |
| 4,020 MiB | 6.2 s | 6.2 s | 18.3 s ¹ | 8.3 s | 3,881 MiB | 9,565 MiB |
| 3,300 MiB | 7.4 s | | 18.4 s ¹ | 7.6 to 10.1 s ², and one crash | 3,203 MiB | 10,234 MiB |
| 2,500 MiB | 8.2 s ² | | out of memory | 8.9 s ² | 2,404 MiB | 10,590 MiB |
| 2,000 MiB | out of memory | | | out of memory | | |

**The small files, and ComfyUI moves the models between RAM and card by itself** ("dynamic VRAM"). That is what it does
unless it is told otherwise, so `memory_flags = ["--disable-comfy-compiler"]` is enough, as in
[the example for a notebook](../../examples/nvidia.toml):

| Free VRAM | 1024 x 1024 | 2048 x 2048 | A change | Most VRAM of ComfyUI | RAM |
| --- | --- | --- | --- | --- | --- |
| 4,020 MiB | 6.9 s | 14.1 s | 9.0 s | 3,889 MiB | 10,230 MiB |
| 3,300 MiB | 7.1 s | 14.5 s | 8.0 s | 3,275 MiB | 10,616 MiB |
| 2,500 MiB | 6.4 s | 18.1 s ¹ | 7.8 s | 2,425 MiB | 10,523 MiB |
| 2,000 MiB | 6.3 s | out of memory | 7.8 s | 2,001 MiB | 10,435 MiB |
| 1,500 MiB | 6.8 s | out of memory | out of memory | 1,490 MiB | 10,817 MiB |

¹ The VAE ran out of memory, and ComfyUI did it again in tiles. ² Not the bytes of the first row.

- **The pictures.** With dynamic VRAM every picture had the bytes of the one that was painted with all the memory free.
  With the usual options that held down to 4 GiB. Below that most differed, and so did all for which the VAE worked in
  tiles: the same picture to the eye, 27.5 to 31.7 dB apart (PSNR).
- **The small files give other pictures than today's, and about as good ones.** Two judges compared nine pairs, each from one
  prompt of about 215 words and one seed, without knowing which was which. Both preferred the small files three times and
  today's three times. In the other three, at least one of them saw no difference that mattered. Together they counted 58 wrong
  details with the small files and 55 with today's, 44 and 40 faults of drawing, and in no pair a difference in sharpness,
  noise or colours. The judges were language models that can see, not people.
- **For changing pictures, today's files are a little more exact.** With nine changes, one of each picture, both judges saw no
  difference in seven. In the other two both clearly preferred today's files: with the small ones a blue gem that had to
  stay became green, and a dress got shorter. A change took 8.5 s with the small files and dynamic VRAM, and 10.2 s with today's.
- **What to set**, as far as this can tell:

  | Card | Files | Options |
  | --- | --- | --- |
  | 12 GB | today's | none. The 11,512 MiB that have to be free leave 776 MiB for a desktop |
  | 8 GB | the small ones | `vram_mib = 7000`, `ram_mib = 6500`. Today's files work too, more slowly, with `ram_mib = 10500` |
  | 4 GB | the small ones | `memory_flags = ["--disable-comfy-compiler"]`, `vram_mib = 2000`, `ram_mib = 11000` |

  With 2,000 MiB for `vram_mib`, 2,512 MiB have to be free, which is about the least with which every kind of job above
  was painted. A job that can never fit is refused before the LLM is touched, and the refusal points to this page.
- **Dynamic VRAM keeps the files in the RAM**, whatever the card has: 9,300 to 10,800 MiB went with the small files and
  16,900 to 18,600 MiB with today's, which then painted in 11 to 13 s with 4 GiB free.
  [#16878](https://github.com/Comfy-Org/ComfyUI/issues/16878), a text encoder that waits forever, did not happen in 34 jobs.
  The usual options still switch it off: they are what the 16 GB were tried with, and
  [changing that](../../ROADMAP.md#smaller-cards) needs more than three jobs with today's files.
- **`--novram` and `--lowvram`** put the text encoder on the processor: 38 to 51 s instead of 6 to 9, all cores busy, and
  another picture of the same scene. They got along with 2,000 MiB where the usual options did not, but so did dynamic VRAM.
  `--reserve-vram=0.5` gave the same pictures at 2,500 MiB as the usual 1.0.
- **One crash of the driver**, in one of four changes with 3,300 MiB free and the usual options: "Memory access fault by GPU
  node-1 … Page not present". It was `backend_crashed` after 44 s and the LLM came back. ROCm left a file of 1.6 GB in
  `app/` of the installation, `gpucore.<pid>.gpu`, which nobody removes. The library knows a variable
  `HSA_DISABLE_COREDUMP_ON_EXCEPTION`. Whether that helps was not seen, because the fault did not come again.

## How long a prompt should be

One scene, described in seven lengths, each with everything that the shorter ones say and a few details more. Two
pictures of each at 1344 x 768, compared with a list of the details by somebody who did not know which prompt a
picture came from:

| Words | Tokens | Details in the prompt | Right in the picture | Plain faults in a picture | Most VRAM in use |
| --- | --- | --- | --- | --- | --- |
| 37 | 60 | 3 | 100 % | 1.5 | 13,303 MiB |
| 94 | 125 | 9 | 94 % | 0.5 | 13,303 MiB |
| 192 | 234 | 14 | 86 % | 2.5 | 13,303 MiB |
| 270 | 323 | 19 | 79 % | 4 | 13,302 MiB |
| 349 | 412 | 26 | 63 % | 7.5 | 13,302 MiB |
| 511 | 597 | 37 | 66 % | 8.5 | 13,344 MiB |
| 696 | 807 | 37 | 59 % | 8.5 | 13,336 MiB |

- **Memory and time do not limit the prompt.** ComfyUI fills every prompt up to 512 tokens, about 400 English words, so
  a shorter one saves nothing. Painting took 7 to 11 s, whatever the length. The same goes for smaller cards: what has to
  fit there are the models.
- **The model does.** With more than about fifteen details it begins to double things and to misplace them. That is why
  the [skill](../../examples/skills/image-generation/SKILL.md) asks for 150 to 220 words.
- **Between 150 and 180 words the length makes no difference.** Two other scenes in 150, 165, 175 and 180 words, five
  pictures of each, 40 in all: 94, 94, 96 and 92 % of the details were right, which is less than the difference between
  two pictures of the same prompt. So the longer prompt simply shows more: 12.4 right details instead of 9.8. (Marked
  once and not blind, because the additional things give the length away.)
- Large things, colours, materials and places came out well at every length. The exact number of small things, the
  time on a clock, and small things below or between others hardly ever did.
- **Three is already luck.** "Three large yellow pumpkins" became three in 7 of 20 pictures, mostly four otherwise. Asking
  for them in one row, in three colours, or as a large one between two small ones made it 7 of 15.
- Lettering: "KÁVÉ & KÖNYV" in capitals was right 6 times out of 6, in small letters once out of 4. With ő, ű, í or longer
  words also capitals were right only once out of 5. `image.edit` could not repair wrong letters either, 0 of 3.

## How a job runs

1. **A ComfyUI for this job only** is started on a free port of the loopback interface. It ends with the job.
   Then the kernel takes back all its memory, whatever state it was in. ComfyUI could keep
   running and only drop its models, but nothing tells when it has done so, and a second job in the same process
   is what [#18235](https://github.com/Comfy-Org/ComfyUI/issues/18235) reports as broken on this card.
2. **The workflow is built in the code**, after ComfyUI's own templates for this model. What a client said
   only appears as the value of an input. It chooses neither nodes nor files.
3. **The picture is checked**: its PNG structure, its size, and that it is more than a single colour, which is how
   broken numbers end.

The process gets these flags:

| Flag | Why |
| --- | --- |
| `--disable-all-custom-nodes`, `--offline` | No foreign code and no services on the internet |
| `--disable-metadata` | Otherwise the prompt is in every picture that you pass on |
| `--input-directory`, `--output-directory`, `--temp-directory` | The staging directory of the job, which is deleted afterwards |
| `--database-url=sqlite:///:memory:`, `--cache-none` | Nothing is worth keeping for the next job |
| `--disable-dynamic-vram` | [#16878](https://github.com/Comfy-Org/ComfyUI/issues/16878): the text encoder can wait forever with it. Read. [Without the flag](#smaller-cards) it did not happen in 34 jobs |
| `--disable-cuda-graphs` | [#16222](https://github.com/Comfy-Org/ComfyUI/issues/16222): wrong results on this card. Read, not tried |
| `--reserve-vram=1.0` | For the desktop |

While a job runs, any program of this user could talk to that ComfyUI: it knows no password. It refuses requests from web
pages of other origins. [SECURITY.md](../../SECURITY.md) has more about that.

## Input pictures

The first picture of an animation is taken. Transparent parts become white, because the model does not know
transparency and most files have black below it. A rotation noted in the file (phones do that) is respected. Tried on
the processor with grey, palette, CMYK and 16-bit files, 64 x 37, 3000 x 200 and 48 megapixels.

## What can go wrong

| What happens | What the client sees |
| --- | --- |
| Something is missing in the directory, or this user may not use it | The backend is `unavailable`, and `list_backends` says which file |
| Another PyTorch is installed than the one that has painted here | The backend is `untried` and names it. Jobs are taken |
| Another program takes the port before ComfyUI does | Nothing: it is started again on another port. A ComfyUI is only spoken to if it names the arguments that it was started with |
| Too little VRAM even without the LLM | `insufficient_vram`, before the LLM is touched. If the card can never have that much, the hint names [smaller cards](#smaller-cards) |
| Out of memory while painting | `backend_out_of_memory`, also for "VRAM grow failed", which is how dynamic VRAM says it |
| ComfyUI refuses the workflow, or a node fails | `backend_failed` with what it said |
| ComfyUI dies | `backend_crashed` with its exit status and the end of its log |
| The picture is a single colour | `invalid_artifact` |

In all these cases the LLM comes back as after a good job.

The log of each job is in `~/.local/state/local-ai-orchestrator/logs/<job>.comfyui.log`.

## Updating

A new version of ComfyUI, PyTorch or the model needs a look at three things, in this order:

1. `scripts/install-comfyui.sh`: versions, commit and checksums. Leave only the first line of
   `scripts/comfyui-packages.txt`, install into another directory, so that the working one stays, and put the
   `installed.txt` from there into the list when everything below has worked.
2. `tests/compat/comfyui/record.py` starts the installed ComfyUI on the processor, without the card, and writes down what
   nodes and answers this backend relies on. The simulated ComfyUI of the tests holds itself to that record.
3. One real picture and one real change, with `directory` pointing to the new installation.

AMD's wheels for gfx1201 come from [their own index](https://stable.repo.amd.com/rocm/whl-next/). ComfyUI's installation
guide names the ones for ROCm 7.2 from pytorch.org, which keep a processor core busy on a system with ROCm 10.2
([#18637](https://github.com/Comfy-Org/ComfyUI/issues/18637), read, not tried).

## Decided against

- **FP8 weights as the default.** They save memory that is not short with 16 GB. On [smaller cards](#smaller-cards) they
  are what to take.
- **FLUX.2 [klein] 9B** and **FLUX.2 [dev]** have a licence for non-commercial use only. The 4B model is Apache 2.0.
- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** can run the same model without Python. It is
  the way out if PyTorch should ever stop working on this card.
- **Strata's own `/v1/images/generations`** only knows another model and cannot change pictures.
