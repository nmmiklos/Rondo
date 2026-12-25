# Pictures on an NVIDIA card

> **Status: not started on an NVIDIA card yet.** This was written on a computer with an AMD card. The part that measures
> the card has only met a stand-in for NVIDIA's library. What the installer brings was installed there once, and ComfyUI
> starts with it, but only on the processor. If you try it, please [send the report](#the-report), also if it simply works.

The way from a fresh Windows 11 to the first picture, for a notebook with 32 GB of RAM and a GeForce RTX 3050 Ti, which has
4 GB of its own. It should be the same for every card from the RTX 20 series on, which is what CUDA 13 supports. Rondo needs
Linux, so it runs in WSL2, the Linux inside Windows. There is no LLM in this yet: the first question is whether it paints.

It downloads about 12 GB and needs about 35 GB of free space on `C:`. The installer cannot check that, because Linux only sees
a virtual disk that looks larger than it is.

## 1. In Windows

Install the newest [driver from NVIDIA](https://www.nvidia.com/drivers/), 580 or newer. It is the only driver you need. Never
install one inside Linux, that would break it.

Open PowerShell **as administrator**, enter this, and restart Windows when it is done:

```powershell
wsl --install -d Ubuntu-24.04
```

After that, open PowerShell in the normal way. The first line writes a new file, so if you have a `.wslconfig` already, add
the settings to that one by hand instead.

```powershell
Set-Content -Path $env:USERPROFILE\.wslconfig -Value "[wsl2]", "memory=22GB", "swap=8GB"
wsl --shutdown
wsl -d Ubuntu-24.04 ~
```

That gives Linux 22 GB of RAM. Without it there would be 16, half of what is there, and others had ComfyUI killed because of
that ([#12988](https://github.com/Comfy-Org/ComfyUI/issues/12988)). The last line opens Ubuntu. The first time, it asks for a
name and a password: invent both. The password stays invisible while you type it. If there is no Ubuntu to open, enter the
command with `--install` once more.

If something goes wrong up to here, for example because virtualization is switched off in the BIOS,
[Microsoft's list](https://learn.microsoft.com/windows/wsl/troubleshooting) helps.

## 2. In Ubuntu

```sh
/usr/lib/wsl/lib/nvidia-smi
```

This has to show your card. If it does not, update the driver in Windows, then enter `wsl --update` and `wsl --shutdown` in
PowerShell. Nothing of what follows can work before it does.

Now these, one after the other. The first one asks for the password from above:

```sh
sudo apt update && sudo apt install -y git curl python3-venv
cd ~ && git clone https://github.com/nmmiklos/Rondo.git && cd Rondo
python3 -m venv .venv && .venv/bin/pip install -e .
scripts/install-comfyui.sh --nvidia --small
```

The last line downloads ComfyUI, PyTorch for CUDA and the model. If it is interrupted, enter it again, and it goes on where it
stopped.

## 3. The first picture

**Save your work and close your other programs first.** ComfyUI has crashed whole computers with NVIDIA cards, the first of them
with an RTX 3050 ([#16246](https://github.com/Comfy-Org/ComfyUI/issues/16246), still open). Those reports are from ComfyUI in
Windows itself. WSL2 uses the same driver, so it may happen here as well. (Read and assumed, not tried.)

```sh
.venv/bin/ai-orchestrator --config examples/nvidia.toml try
explorer.exe .
```

The second line opens the directory in Windows. There you find `rondo-….txt`, the report, and `rondo-….png`, a red fox in
the snow, if it worked. Ctrl-C ends the attempt and cleans up.

Something else to paint, or something smaller, goes at the end of the line: `try prompt="a lighthouse in a storm"`, or
`try width=512 height=512`.

If the report says that the card cannot be measured, although `nvidia-smi` works, write `probe = "torch"` instead of
`probe = "nvidia"` in `examples/nvidia.toml` and try again. Then PyTorch is asked instead of the library of the driver.

## The report

It names the card, the driver, the memory, what PyTorch sees, every step with its time, the highest use of memory, and the
error if there was one, with the end of ComfyUI's log. Each line is saved before the next step begins. So if the computer
crashes, there is a report as well, and its last line is what was going on. The next attempt cleans up after it.

Your name, your home directory and the name of your computer are taken out. Read it nevertheless before you pass it on. The
best place for it is [a new issue](https://github.com/nmmiklos/Rondo/issues).

## How to get rid of it

In PowerShell. The first line deletes this Ubuntu **with everything in it**, and gives the space back. The second one is only
for you if you had no `.wslconfig` before. Otherwise take the two settings out again by hand.

```powershell
wsl --unregister Ubuntu-24.04
Remove-Item $env:USERPROFILE\.wslconfig
```

If you want to keep Ubuntu, delete the directory `Rondo` and, below `~/.local/share` and `~/.local/state`, the two
directories `local-ai-orchestrator`.

## On a Linux of its own

The same from the second part on, with the driver of your distribution, 580 or newer. `nvidia-smi` is enough there without
its path.

## What is not known yet

What the same files and options did on an AMD card, while another program held most of its memory, is in
[the page about ComfyUI](backends/comfyui.md#smaller-cards). That leaves open:

- **Whether it starts at all.**
- **How long a picture takes.** 25 to 60 s is a guess. An RTX 3060 with 12 GB needed 14 s for its first one
  ([measured by others](https://github.com/msb-msb/insiderllm-bench-results/tree/main/image-gen-comfyui-2026-11/rushuna-2026-12-01)).
  For 4 GB we found no measurement of this model at all.
- **How much memory it takes.** About 3.3 of the 4 GB are free on such a notebook
  ([#15433](https://github.com/Comfy-Org/ComfyUI/issues/15433)), so more than half of the files has to wait in the RAM. On
  the AMD card it took up to 10,817 MiB of RAM, and 2,512 MiB had to be free on the card.
- **How good the pictures are.** The files are half as large as the usual ones because their numbers are rounded. On the AMD
  card [painted pictures were as good](backends/comfyui.md#smaller-cards), and two of nine changes of a picture were less exact.
- **How large a picture can be**, and whether [changing one](backends/comfyui.md) fits as well, which takes more.
- **Who uses the memory.** WSL2 does not tell that, and not how busy the card is either
  ([NVIDIA](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). So Rondo can say that too little is free, but not which
  program to close.
- **What it does to the battery.** Rondo keeps its connection to the driver open while it runs, which may keep the card of a
  notebook awake. `try` only runs for one picture, but the daemon runs all the time.
