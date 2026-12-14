#!/usr/bin/env bash
# Safe, idempotent quick-install & preflight checker for grayskull-e150-qwen3
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/danindiana/grayskull-e150-qwen3/main/install.sh | bash
# Or locally:
#   bash install.sh [--dir /path/to/install] [--tt-env /path/to/env.sh] [--skip-clone]

set -euo pipefail

REPO_URL="${GRAYSKULL_E150_QWEN3_REPO:-https://github.com/danindiana/grayskull-e150-qwen3.git}"
INSTALL_DIR="${GRAYSKULL_E150_QWEN3_DIR:-$HOME/grayskull-e150-qwen3}"
TT_ENV_PATH="${TT_ENV_PATH:-}"
SKIP_CLONE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            INSTALL_DIR="$2"; shift 2 ;;
        --tt-env)
            TT_ENV_PATH="$2"; shift 2 ;;
        --skip-clone)
            SKIP_CLONE=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--dir PATH] [--tt-env PATH_TO_ENV_SH] [--skip-clone]"
            exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

ok()   { printf "\033[1;32m[OK]\033[0m   %s\n" "$*"; }
warn() { printf "\033[1;33m[WARN]\033[0m %s\n" "$*"; }
fail() { printf "\033[1;31m[FAIL]\033[0m %s\n" "$*"; }
info() { printf "\033[1;34m[INFO]\033[0m %s\n" "$*"; }

echo "=================================================================="
echo "  Tenstorrent Grayskull e150 LLM Engine — Quick Install & Check"
echo "=================================================================="

# 1. Clone or update repository (idempotent)
if [[ "$SKIP_CLONE" -eq 0 ]]; then
    if [[ -f "./qwen3_e150_ttnn.py" && -f "./gguf_loader.py" ]]; then
        INSTALL_DIR="$(pwd)"
        ok "Detected existing checkout at ${INSTALL_DIR}"
    elif [[ -d "${INSTALL_DIR}/.git" ]]; then
        info "Updating existing checkout at ${INSTALL_DIR}..."
        git -C "${INSTALL_DIR}" pull --ff-only || warn "Could not fast-forward ${INSTALL_DIR}; leaving local state untouched."
        ok "Repository present at ${INSTALL_DIR}"
    elif [[ -d "${INSTALL_DIR}" && -f "${INSTALL_DIR}/qwen3_e150_ttnn.py" ]]; then
        ok "Existing directory detected at ${INSTALL_DIR}"
    else
        command -v git >/dev/null 2>&1 || { fail "git is required to clone ${REPO_URL}"; exit 1; }
        info "Cloning ${REPO_URL} -> ${INSTALL_DIR}..."
        git clone "${REPO_URL}" "${INSTALL_DIR}"
        ok "Cloned into ${INSTALL_DIR}"
    fi
fi

if [[ "$SKIP_CLONE" -eq 1 && -f "./qwen3_e150_ttnn.py" ]]; then
    INSTALL_DIR="$(pwd)"
fi

# 2. Check TT-KMD kernel driver & device nodes (read-only checks, never modifies driver/firmware)
echo ""
info "Checking Tenstorrent kernel driver (tt-kmd) & Grayskull e150 device node..."
if grep -q "^tenstorrent " /proc/modules 2>/dev/null; then
    KMD_VER="$(cat /sys/module/tenstorrent/version 2>/dev/null || echo 'unknown')"
    ok "tenstorrent kernel module loaded (version: ${KMD_VER})"
    if [[ "${KMD_VER}" == 2.* ]]; then
        warn "tt-kmd ${KMD_VER} detected! Grayskull support was dropped in 2.2+; pin tt-kmd 1.33."
    fi
else
    warn "tenstorrent kernel module not loaded. Install tt-kmd 1.33 (Grayskull-compatible) via DKMS."
fi

if [[ -e /dev/tenstorrent/0 ]]; then
    if [[ -r /dev/tenstorrent/0 && -w /dev/tenstorrent/0 ]]; then
        ok "/dev/tenstorrent/0 (Grayskull e150) exists and is accessible by $(whoami)"
    else
        warn "/dev/tenstorrent/0 exists but current user lacks rw permissions. Run: sudo usermod -aG tenstorrent \$USER"
    fi
else
    warn "/dev/tenstorrent/0 not found (available: $(ls /dev/tenstorrent/ 2>/dev/null | tr '\n' ' '))."
fi

# 3. Check 1 GB hugepages
echo ""
info "Checking 1 GB hugepage allocation..."
if [[ -r /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages ]]; then
    HP_TOTAL="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages)"
    HP_FREE="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages)"
    if [[ "${HP_TOTAL}" -ge 4 ]]; then
        ok "1G hugepages: ${HP_TOTAL} total (${HP_FREE} free) — multi-channel DMA ready."
    elif [[ "${HP_TOTAL}" -ge 2 ]]; then
        ok "1G hugepages: ${HP_TOTAL} total (${HP_FREE} free) — sufficient for single-card e150."
        info "For concurrent dual-card e150 + e75 multi-channel DMA, allocate 4x 1G hugepages:"
        info "  echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
    else
        warn "Only ${HP_TOTAL} x 1G hugepages configured. Allocate at least 2 (4 recommended):"
        info "  echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
    fi
else
    warn "1G hugepages sysfs entry not found; verify tenstorrent-hugepages.service."
fi

# 4. Check tt-metal v0.55.0 environment
echo ""
info "Checking tt-metal (Grayskull v0.55.0) Python environment..."
if [[ -z "${TT_ENV_PATH}" ]]; then
    for cand in \
        "${INSTALL_DIR}/../env.sh" \
        "$HOME/tenstorrent-grayskull-build-env/env.sh" \
        "${TT_METAL_HOME:-}/../../env.sh"; do
        if [[ -f "${cand}" ]]; then
            TT_ENV_PATH="$(cd "$(dirname "${cand}")" && pwd)/$(basename "${cand}")"
            break
        fi
    done
fi

if [[ -n "${TT_ENV_PATH}" && -f "${TT_ENV_PATH}" ]]; then
    ok "Found Tenstorrent environment script: ${TT_ENV_PATH}"
    # shellcheck disable=SC1090
    source "${TT_ENV_PATH}" >/dev/null 2>&1 || true
    if python3 -c "import torch, numpy, ttnn" >/dev/null 2>&1; then
        ok "Python dependencies verified (torch, numpy, ttnn import cleanly)"
    else
        warn "Failed importing torch/numpy/ttnn after sourcing ${TT_ENV_PATH}"
    fi
else
    warn "No env.sh found automatically. Activate your tt-metal v0.55.0 (ARCH_NAME=grayskull) python_env."
fi

# 5. Check optional local weight sources (HuggingFace safetensors OR GGUF — no Ollama daemon required)
echo ""
info "Checking optional cached GGUF weight blobs (direct HuggingFace safetensors dirs also supported)..."
OLLAMA_MANIFEST_DIR="/usr/share/ollama/.ollama/models/manifests/registry.ollama.ai/library"
for spec in "qwen3/4b-q4_K_M" "qwen3/0.6b" "deepseek-r1/7b-qwen-distill-q8_0"; do
    if [[ -r "${OLLAMA_MANIFEST_DIR}/${spec}" ]]; then
        ok "Local GGUF manifest readable: ${spec/\//:}"
    else
        info "Optional GGUF blob not cached locally: ${spec/\//:} (you can pass --model-path /path/to/hf_safetensors_dir or any .gguf file)"
    fi
done

# 6. Summary & Next Steps
echo ""
echo "=================================================================="
echo "  Installation / Preflight Complete"
echo "=================================================================="
echo "Next steps (Ollama daemon is NOT required):"
if [[ -n "${TT_ENV_PATH}" ]]; then
    echo "  1. source \"${TT_ENV_PATH}\""
else
    echo "  1. source /path/to/tenstorrent-grayskull-build-env/env.sh"
fi
echo "  2. cd \"${INSTALL_DIR}\""
echo "  3. Start standalone OpenAI-compatible Qwen3 server on 127.0.0.1:11437:"
echo "       python3 e150_server.py --model qwen3:4b-q4_K_M --max-seq-len 8192 --kv-offload auto"
echo "     Or directly from a HuggingFace safetensors directory:"
echo "       python3 e150_server.py --model-path /path/to/Qwen3-4B --max-seq-len 8192 --kv-offload auto"
echo "  4. Start standalone DeepSeek-R1-Distill-Qwen-7B server on 127.0.0.1:11438:"
echo "       python3 deepseek-r1-7b/e150_deepseek_server.py --profile bfp4_mlp --max-seq-len 16384 --kv-offload auto"
echo "  5. Run full test suite:"
echo "       pytest -v tests/ deepseek-r1-7b/tests/"
