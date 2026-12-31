"""A stand-in for ComfyUI: takes the same options, checks a workflow against what the real one has
said about its nodes (see tests/compat/comfyui/record.py), and answers in the same words. It draws a
test pattern or plays a beep, never touches a GPU, and misbehaves as the file ``behaviour`` next to it
says.

``install`` puts it where the real one would be."""

import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
MODELS = (
    "diffusion_models/flux-2-klein-4b.safetensors",
    "text_encoders/qwen_3_4b.safetensors",
    "vae/flux2-vae.safetensors",
)
SMALL_MODELS = (
    "diffusion_models/flux-2-klein-4b-fp8.safetensors",
    "text_encoders/qwen_3_4b_fp4_flux2.safetensors",
    "vae/flux2-vae.safetensors",
)
MUSIC_MODELS = ("checkpoints/ace_music_v1_flash_int8_convrot.safetensors",)
_LOADERS = {
    "CheckpointLoaderSimple": ("ckpt_name", "checkpoints"),
    "UNETLoader": ("unet_name", "diffusion_models"),
    "CLIPLoader": ("clip_name", "text_encoders"),
    "VAELoader": ("vae_name", "vae"),
}


def packages_in(name):
    """What the installer leaves in ``installed.txt``: one of its lists, without the comments."""
    lines = (HERE.parents[1] / "scripts" / name).read_text().splitlines(keepends=True)
    return "".join(line for line in lines if not line.startswith("#"))


def install(root, behaviour="works", models=MODELS, packages="comfyui-packages.txt"):
    app = root / "app"
    for file in (root / "models" / name for name in models):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    (root / "installed.txt").write_text(packages_in(packages))
    app.mkdir()
    for name in ("comfyui.py", "comfyui_contract.json"):
        (app / name.replace("comfyui.py", "main.py")).symlink_to(HERE / name)
    (app / "behaviour").write_text(behaviour)
    python = root / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    return root


def read_options(argv, takes_a_value):
    """As strict as the real one: what it does not know ends it."""
    options = {}
    for argument in argv:
        name, equals, value = argument.partition("=")
        if name not in takes_a_value or takes_a_value[name] != bool(equals):
            sys.exit(f"main.py: error: unrecognized arguments: {argument}")
        options[name] = value
    return options


def objections(workflow, nodes):
    """What the real ComfyUI would refuse: unknown nodes and inputs, and links that do not fit."""
    if not any(node["class_type"] in ("SaveImage", "SaveAudioAdvanced") for node in workflow.values()):
        yield "Prompt has no outputs"
    for name, node in workflow.items():
        kind, inputs = nodes.get(node["class_type"]), node["inputs"]
        if kind is None:
            yield f"{name}: node type {node['class_type']} not found"
            continue
        known = kind["required"] | kind["optional"]
        yield from (f"{name}: {i} is missing" for i in kind["required"].keys() - inputs.keys())
        for wanted, value in inputs.items():
            if wanted not in known:
                yield f"{name}: there is no input {wanted}"
            elif isinstance(value, list):
                source = workflow.get(value[0])
                outputs = nodes[source["class_type"]]["outputs"] if source else []
                if not 0 <= value[1] < len(outputs) or outputs[value[1]] != known[wanted]:
                    yield f"{name}: {wanted} should be {known[wanted]}"
            elif not isinstance(value, _VALUES[known[wanted]]):
                yield f"{name}: {value!r} is not {known[wanted]}"


_VALUES = {"INT": int, "FLOAT": float, "STRING": str, "COMBO": str, "BOOLEAN": bool}


def serve(argv):
    contract = json.loads((HERE / "comfyui_contract.json").read_text())
    behaviour = (HERE / "behaviour").read_text()
    options = read_options(argv, contract["takes_a_value"])
    history, asked = {}, set()
    print("\x1b[32m[INFO]\x1b[0m this is not the real ComfyUI", flush=True)
    if behaviour == "does not start":
        sys.exit("ModuleNotFoundError: No module named 'torch'")
    if behaviour == "is deaf":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    def run(job, workflow):
        time.sleep(0.3)
        done = {"outputs": {}, "status": {"status_str": "error", "messages": [["execution_start", {}]]}}
        if behaviour == "crashes":
            os.kill(os.getpid(), signal.SIGSEGV)
        elif behaviour == "hangs":
            return
        elif behaviour in FAILURES:
            names = ("node_type", "exception_type", "exception_message")
            error = dict(zip(names, FAILURES[behaviour], strict=True))
            done["status"]["messages"].append(["execution_error", error])
        elif behaviour == "is interrupted":
            done["status"]["messages"].append(["execution_interrupted", {}])
        else:
            done["status"] = {"status_str": "success", "messages": []}
            if workflow["save"]["class_type"] == "SaveImage":
                saved = {"images": [{"filename": draw(workflow), "type": "output"}]}
            else:
                saved = {"audio": [{"filename": play(workflow), "subfolder": "", "type": "output"}]}
            done["outputs"]["save"] = saved
        history[job] = done
        if behaviour == "crashes afterwards":
            time.sleep(1)
            os.kill(os.getpid(), signal.SIGSEGV)

    def draw(workflow):
        width, height = (workflow["canvas"]["inputs"][side] for side in ("width", "height"))
        if "file" in workflow:
            Path(options["--input-directory"], workflow["file"]["inputs"]["image"]).read_bytes()
            width, height = 1360, 768
        name = workflow["save"]["inputs"]["filename_prefix"] + "_00001_.png"
        path = Path(options["--output-directory"], name)
        if behaviour == "only says that it has painted":
            pass
        elif behaviour == "paints a single colour":
            write_flat_png(path, width, height)
        else:
            write_png(path, width + 16 * (behaviour == "paints another size"), height, seed=1)
        return behaviour.removeprefix("says it is ") if behaviour.startswith("says it is ") else name

    def play(workflow):
        """Not a real FLAC, because the stand-in for ffmpeg only copies it."""
        name = workflow["save"]["inputs"]["filename_prefix"] + "_00001.flac"
        pitch = 0 if behaviour == "plays nothing" else 440
        write_wav(Path(options["--output-directory"], name), seconds=1, pitch_hz=pitch)
        return name

    def missing_files(workflow):
        for node in workflow.values():
            if node["class_type"] in _LOADERS:
                name, folder = _LOADERS[node["class_type"]]
                if not Path(options["--models-directory"], folder, node["inputs"][name]).is_file():
                    yield f"Value not in list: {name}"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/system_stats":
                self.reply(200, {"system": {"argv": sys.argv}})
            elif self.path.startswith("/api/history/"):
                job = self.path.rpartition("/")[2]
                if behaviour == "hangs up once" and job not in asked:
                    asked.add(job)
                    return
                self.reply(200, {job: history[job]} if job in history else {})
            else:
                self.reply(404, {})

        def do_POST(self):
            workflow = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
            received = {"argv": argv, "workflow": workflow, "cwd": os.getcwd(), "env": dict(os.environ)}
            (HERE / "received.json").write_text(json.dumps(received))
            problems = [*objections(workflow, contract["nodes"]), *missing_files(workflow)]
            if behaviour == "refuses":
                problems.append("Value not in list: vae_name")
            if self.path != "/api/prompt" or problems:
                error = {"type": "prompt_outputs_failed_validation", "message": "; ".join(problems)}
                self.reply(400, {"error": error, "node_errors": {}})
                return
            job = "7\r\nX: y" if behaviour == "has an odd number for it" else str(uuid.uuid4())
            threading.Thread(target=run, args=(job, workflow), daemon=True).start()
            self.reply(200, {"prompt_id": job, "number": 0, "node_errors": {}})

        def reply(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    ThreadingHTTPServer((options["--listen"], int(options["--port"])), Handler).serve_forever()


FAILURES = {
    "fails": ("LoadImage", "PIL.UnidentifiedImageError", "cannot identify image file"),
    "runs out of memory": ("VAEDecode", "torch.OutOfMemoryError", "HIP out of memory. Tried to allocate"),
    "cannot grow on the card": ("SamplerCustomAdvanced", "RuntimeError", "VRAM grow failed: 113246208 bytes"),
}


def write_flat_png(path, width, height):
    import struct
    import zlib

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\0" * (height * (width * 3 + 1)))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


if __name__ == "__main__":
    from local_ai_orchestrator.backends.testdata import write_png, write_wav

    HERE = Path(sys.argv[0]).parent
    serve(sys.argv[1:])
