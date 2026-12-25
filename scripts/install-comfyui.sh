#!/usr/bin/env bash
# Installs what the `comfyui` backend needs: ComfyUI, a Python of its own with AMD's ROCm wheels for
# gfx1201 (RX 9070 series), and FLUX.2 [klein] 4B. About 19 GB to download, 25 GB on the disk, and 30 GB
# while the packages are being unpacked.
#
#     scripts/install-comfyui.sh [--nvidia] [--small] [DIRECTORY]
#
# --nvidia brings PyTorch for CUDA 13.2 instead, which needs NVIDIA's driver 580 or newer.
# --small brings files of the same model that are half as large, for a card with little memory.
# With both it is 12 GB to download, 16 GB on the disk and 24 GB meanwhile. Nobody has painted on an NVIDIA
# card with it yet, see docs/nvidia.md.
#
# Everything ends up below that one directory, and deleting it is all it takes to get rid of it. No root,
# no system packages. All versions are pinned, those of the Python packages in comfyui-packages*.txt. The commit
# of ComfyUI and the checksums of the models are checked, the packages are not. After an interruption, start
# it again: what is complete stays, downloads go on where they stopped.
set -euo pipefail

usage() {
    echo "usage: ${0##*/} [--nvidia] [--small] [DIRECTORY]" >&2
    exit 2
}
card=amd files=usual
while [[ ${1:-} == -* ]]; do
    case $1 in
    --nvidia) card=nvidia ;;
    --small) files=small ;;
    *) usage ;;
    esac
    shift
done
[[ $# -le 1 ]] || usage
root=$(realpath --canonicalize-missing -- "${1:-${XDG_DATA_HOME:-$HOME/.local/share}/local-ai-orchestrator/comfyui}")
lists=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")

uv_version=0.14.0
pip_version=26.3.1
python_version=3.13
if [[ $card == nvidia ]]; then
    packages=$lists/comfyui-packages-nvidia.txt
    listed="resolved beforehand"
    build=+cu
    packages_gb=16 # while they are being unpacked
    torch=("torch==2.15.0+cu132" "torchvision==0.29.2+cu132" "torchaudio==2.11.1+cu132")
    torch_from=(--extra-index-url https://download.pytorch.org/whl/cu132) # NVIDIA's libraries are on PyPI
else
    packages=$lists/comfyui-packages.txt
    listed="tried"
    build=+rocm
    packages_gb=14
    torch=(
        "torch[device-gfx1201]==2.15.0+rocm10.2.0"
        "torchvision[device-gfx1201]==0.29.2+rocm10.2.0"
        "torchaudio==2.11.1+rocm10.2.0"
    )
    torch_from=(--index-url https://stable.repo.amd.com/rocm/whl-next/)
fi
[[ $files == small ]] && models_gb=8 || models_gb=16
comfyui_tag=v0.50.0
comfyui_commit=908b255d84823bcd8449ce149bdd1ef3706a6490
klein=https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/e7b7dc27f91deacad38e78976d1f2b499d76a294
klein_fp8=https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/5b4408e59397a4a37ccb46afe426d8ed86379441
comfy=https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/resolve/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files

say() { printf '%(%T)T  %s\n' -1 "$*"; }

fetch() { # DIRECTORY NAME SHA256 URL
    local file=$root/models/$1/$2
    if [[ -f $file ]]; then
        say "$2 is there"
        return
    fi
    mkdir -p "${file%/*}"
    curl --fail --silent --show-error --location --retry 5 --continue-at - --output "$file.part" "$4"
    if ! sha256sum --check --status <<<"$3  $file.part"; then
        rm -- "$file.part"
        say "$2 has a wrong checksum and was deleted" >&2
        return 1
    fi
    mv -- "$file.part" "$file"
    say "$2 is complete, its checksum is right"
}

places() { # DIRECTORY NAME
    printf '%s\n' "$root/models/$1/$2" "$root/models/$1/$2.part"
}

models() { # WHAT TO DO WITH EACH
    if [[ $files == small ]]; then
        "$1" diffusion_models flux-2-klein-4b-fp8.safetensors \
            97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6 \
            "$klein_fp8/flux-2-klein-4b-fp8.safetensors"
        "$1" text_encoders qwen_3_4b_fp4_flux2.safetensors \
            3eab03a77adb0ee5304a4e677d5c10ac22f9049c1d7c894adca4f8bb39206ca8 \
            "$comfy/text_encoders/qwen_3_4b_fp4_flux2.safetensors"
    else
        "$1" diffusion_models flux-2-klein-4b.safetensors \
            ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343 "$klein/flux-2-klein-4b.safetensors"
        "$1" text_encoders qwen_3_4b.safetensors \
            6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a "$comfy/text_encoders/qwen_3_4b.safetensors"
    fi
    "$1" vae flux2-vae.safetensors \
        868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3 "$comfy/vae/flux2-vae.safetensors"
}

is_the_commit() { # DIRECTORY
    [[ $(git -C "$1" rev-parse HEAD 2>/dev/null) == "$comfyui_commit" ]]
}

packages_are_there() {
    [[ -f $root/installed.txt && -x $root/venv/bin/python ]]
}

compare_packages() { # PYTHON
    if ! "$1" -m pip freeze | diff <(grep --invert-match '^#' "$packages") - >&2; then
        say "these packages are not those that were $listed (above, < was $listed, > is here)." \
            "To get them, delete $root/venv and start this again" >&2
    fi
}

program() {
    export UV_PYTHON_INSTALL_DIR=$root/python UV_CACHE_DIR=$root/cache/uv UV_NO_CONFIG=1 UV_NO_PROGRESS=1
    # pip unpacks gigabytes into TMPDIR, and /tmp is in memory on many machines.
    export PIP_CACHE_DIR=$root/cache/pip TMPDIR=$root/cache/tmp PIP_DISABLE_PIP_VERSION_CHECK=1
    local uv=$root/uv/bin/uv python=$root/venv/bin/python
    if [[ ! -e $root/app ]]; then
        rm -rf -- "$root/app.part" # of a run that was interrupted
        git clone --quiet --depth 1 --branch "$comfyui_tag" -c advice.detachedHead=false \
            https://github.com/Comfy-Org/ComfyUI "$root/app.part"
        is_the_commit "$root/app.part" || {
            say "ComfyUI $comfyui_tag is not the commit that was checked" >&2
            return 1
        }
        mv -- "$root/app.part" "$root/app"
    fi
    is_the_commit "$root/app" || {
        say "$root/app is not ComfyUI $comfyui_tag. Delete it and start this again," \
            "or install into another directory" >&2
        return 1
    }
    say "ComfyUI $comfyui_tag is there"
    if packages_are_there; then
        compare_packages "$python"
        say "the Python packages are there"
        return
    fi
    rm -f -- "$root/installed.txt"
    rm -rf -- "$root/venv"
    mkdir -p "$TMPDIR"
    if [[ ! -x $uv ]]; then
        rm -rf -- "$root/uv" # of a run that was interrupted
        python3 -m venv "$root/uv"
        "$root/uv/bin/pip" install --quiet "uv==$uv_version"
    fi
    # uv only brings Python: it refuses AMD's wheels, because one of them has a program called "amdclang++".
    "$uv" venv --quiet --python "$python_version" --managed-python "$root/venv"
    "$uv" pip install --quiet --python "$python" "pip==$pip_version"
    "$python" -m pip install --quiet --constraint "$packages" "${torch_from[@]}" "${torch[@]}"
    say "PyTorch is there"
    # ComfyUI only asks for "torch". The constraints also keep that from being replaced by a build for other cards.
    "$python" -m pip install --quiet --constraint "$packages" --requirement "$root/app/requirements.txt"
    "$python" -m pip check
    compare_packages "$python"
    "$python" -m pip freeze >"$root/cache/installed.txt"
    mv -- "$root/cache/installed.txt" "$root/installed.txt"
    rm -r -- "$root/cache"
    say "the Python packages are there: $(wc -l <"$root/installed.txt")"
}

gb_of() { # FILE OR DIRECTORY..., as far as they are there
    local bytes
    bytes=$({ du --summarize --total --block-size=1 -- "$@" 2>/dev/null || true; } | tail -n 1 | cut --fields=1)
    echo $((bytes / 1000000000))
}

mkdir -p "$root"
exec {lock}>"$root/.lock" # a download that goes on after this script was killed holds it as well
flock --nonblock "$lock" || {
    say "somebody is installing into $root already" >&2
    exit 1
}
if packages_are_there && ! grep --quiet "^torch==.*$build" "$root/installed.txt"; then
    there=$(grep '^torch==' "$root/installed.txt" || echo "or none at all")
    say "$root has the PyTorch for another card, $there. Delete $root/venv" \
        "and start this again, or install into another directory" >&2
    exit 1
fi
free_gb=$(($(df --output=avail --block-size=1 "$root" | tail -n 1) / 1000000000))
mapfile -t wanted < <(models places)
needed_gb=$((models_gb - $(gb_of "${wanted[@]}")))
if ! packages_are_there; then
    needed_gb=$((needed_gb + packages_gb - $(gb_of "$root"/{app,app.part,python,uv,cache,venv})))
fi
if ((free_gb < needed_gb)); then
    say "$root has $free_gb GB of free space, $needed_gb GB are needed" >&2
    exit 1
fi
say "installing into $root"
set -m # gives the downloads a process group of their own, to end all of it at once
models fetch &
downloads=$!
set +m
trap 'set +e; kill -- "-$downloads" 2>/dev/null; pkill --parent $$' EXIT
program
wait "$downloads"
trap - EXIT
say "done: $(du --summarize --block-size=GB "$root" | cut --fields=1)"
