# Builds a self-contained Gufo runtime image with the Dual-GPU (gfx1151;gfx1201)
# hy4flash extension pre-installed. Uses Gufo's minimal Nix-based runtime image
# directly (no Ubuntu base layer).
#
# Build:
#   podman build -t hy4-dual-gpu .
#
# Run (example with Hy4.1-flash-HaloTQ-v4):
#   podman run --rm -it --name gufo-hy4-9000 \
#     --security-opt seccomp=unconfined --ipc=host \
#     --device /dev/kfd --device /dev/dri \
#     --group-add keep-groups --ulimit memlock=-1:-1 \
#     -p 9000:9000 \
#     -e ROCR_VISIBLE_DEVICES=0,1 \
#     -e HY4_DUAL_GPU=1 \
#     -e HY4_DUAL_HOT_EXPERTS=112 \
#     -v /path/to/models:/models:ro \
#     hy4-dual-gpu \
#     gufo serve llm \
#       --model /models/Hy4.1-flash-HaloTQ-v4/4.0bpw \
#       --dfly-model /models/Hy4.1-flash-HaloTQ-v4/drafter/Hy4.1-flash-DFly2.1.safetensors \
#       --mmproj /models/Hy4.1-flash-HaloTQ-v4/vision/mmproj-Hy4.1-flash-BF16.gguf \
#       --served-model-name hy4.1-flash \
#       --host 0.0.0.0 --port 9000 \
#       --context 262144 --sessions 1

FROM ghcr.io/gufo-org/toolboxes/gufo-runtime:latest

COPY . /tmp/hy4-gufo-dual-gpu-extension
RUN gufo extension install /tmp/hy4-gufo-dual-gpu-extension --yes \
    && rm -rf /tmp/hy4-gufo-dual-gpu-extension
