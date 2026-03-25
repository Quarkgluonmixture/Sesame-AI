#!/usr/bin/env bash
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; exit 1; }

echo "== DGX Spark Sesame Maya preflight =="

command -v docker >/dev/null 2>&1 || fail "docker not found"
pass "docker found"

docker compose version >/dev/null 2>&1 || fail "docker compose plugin not available"
pass "docker compose available"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi command failed"
  pass "nvidia-smi works on host"
else
  fail "nvidia-smi not found on host"
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  warn "HF_TOKEN is not set in current shell (okay if you use .env only)"
else
  pass "HF_TOKEN is present in shell"
fi

echo "Checking NVIDIA container runtime access..."
if docker run --rm --gpus=all nvcr.io/nvidia/cuda:13.0.1-runtime-ubuntu24.04 nvidia-smi >/dev/null 2>&1; then
  pass "GPU is visible inside container"
else
  warn "GPU check in container failed. Verify NVIDIA Container Runtime for Docker"
fi

echo "Preflight checks complete."
