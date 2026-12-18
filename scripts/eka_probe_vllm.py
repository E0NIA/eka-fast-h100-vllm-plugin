"""Quick CPU-only probe to inspect gumbel.py, mamba_utils.py (precopy/postprocess), and mla_attention.py."""
import os
import subprocess
import sys
import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"

def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"], cwd=os.path.join(p, "vllm_patch"),
                   check=True)

image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .run_function(_bake)
         .pip_install("pandas", "datasets"))
app = modal.App("eka1-probe-vllm")

@app.function(image=image, volumes={"/vol": VOL}, timeout=600)
def inspect():
    import vllm
    base = os.path.dirname(vllm.__file__)
    def show(rel, start, end):
        p = os.path.join(base, rel)
        print(f"\n=== {rel} [{start}:{end}] ===")
        lines = open(p).read().splitlines()
        for i in range(max(0, start - 1), min(len(lines), end)):
            print(f"{i+1:4d}: {lines[i]}")

    show("v1/worker/gpu/sample/gumbel.py", 250, 390)
    show("v1/worker/mamba_utils.py", 530, 650)
    show("v1/worker/mamba_utils.py", 1180, 1300)
    show("model_executor/layers/attention/mla_attention.py", 425, 580)

@app.local_entrypoint()
def main():
    inspect.remote()
