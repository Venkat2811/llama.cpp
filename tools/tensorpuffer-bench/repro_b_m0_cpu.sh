#!/usr/bin/env bash
# Reproduce the TensorPuffer Direction-B / M0 or M1 llama.cpp toy row.
#
# Set N_GPU_LAYERS=0 for CPU and N_GPU_LAYERS=999/all for GPU.
#
# M0 is embedded/in-process. Its headline warm metric is the local
# stash -> load -> import path inside the cold process. The second
# process with TPUF_BENCH_SKIP_STASH=1 is a restart/S3 visibility probe,
# not the embedded M0 row. Set TPUF_M0_REPORT_CROSS_PROCESS=1 only when
# you intentionally want that slower restart probe as the headline.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TPUF_MODE="${TPUF_MODE:-M0}"
TPUF_MODE="${TPUF_MODE^^}"
if [[ "${TPUF_MODE}" != "M0" && "${TPUF_MODE}" != "M1" ]]; then
  echo "error: TPUF_MODE must be M0 or M1, got ${TPUF_MODE}" >&2
  exit 1
fi
N="${N:-8}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-8}"
MAX_TOKENS="${MAX_TOKENS:-24}"
N_GPU_LAYERS="${N_GPU_LAYERS:-0}"
if [[ -z "${DEVICE_LABEL:-}" ]]; then
  if [[ "${N_GPU_LAYERS}" == "0" ]]; then
    DEVICE_LABEL="CPU"
  else
    DEVICE_LABEL="GPU"
  fi
fi
RUN_ID="${RUN_ID:-rtx-llamacpp-b-${TPUF_MODE,,}-${DEVICE_LABEL,,}-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT_DIR="${OUT_DIR:-/tmp/${RUN_ID}}"
TPUF_M0_REPORT_CROSS_PROCESS="${TPUF_M0_REPORT_CROSS_PROCESS:-0}"

LLAMA_BIN="${LLAMA_BIN:-${ROOT}/build-rtx-tpuf/bin/llama-tensorpuffer-bench}"
MODEL="${MODEL:-${HOME}/.cache/huggingface/hub/models--bartowski--Llama-3.2-3B-Instruct-GGUF/snapshots/5ab33fa94d1d04e903623ae72c95d1696f09f9e8/Llama-3.2-3B-Instruct-Q4_K_M.gguf}"
TENSORPUFFER_LIB_DIR="${TENSORPUFFER_LIB_DIR:-${ROOT}/../../../../tensorpuffer/target/release}"
TENSORPUFFER_ROOT="${TENSORPUFFER_ROOT:-${ROOT}/../../../../tensorpuffer}"
TPUF_DAEMON_BIN="${TPUF_DAEMON_BIN:-${TENSORPUFFER_ROOT}/target/release/tp-puffer-shm-daemon}"

export LD_LIBRARY_PATH="${TENSORPUFFER_LIB_DIR}:${ROOT}/build-rtx-tpuf/bin:${LD_LIBRARY_PATH:-}"
export TPUF_S3_ENDPOINT="${TPUF_S3_ENDPOINT:-http://127.0.0.1:9100}"
export TPUF_BUCKET="${TPUF_BUCKET:-tensorpuffer}"
export TPUF_S3_BUCKET="${TPUF_S3_BUCKET:-${TPUF_BUCKET}}"
export TPUF_S3_ACCESS_KEY="${TPUF_S3_ACCESS_KEY:-minioadmin}"
export TPUF_S3_SECRET_KEY="${TPUF_S3_SECRET_KEY:-minioadmin}"
export TPUF_S3_REGION="${TPUF_S3_REGION:-us-east-1}"
export TPUF_KVBM_NAMESPACE="${TPUF_KVBM_NAMESPACE:-${RUN_ID}}"
export TPUF_KVBM_S3_PREFIX="${TPUF_KVBM_S3_PREFIX:-kv/cabi/${RUN_ID}}"
export TPUF_FOYER_RAM_BYTES="${TPUF_FOYER_RAM_BYTES:-536870912}"
export TPUF_FOYER_SSD_BYTES="${TPUF_FOYER_SSD_BYTES:-2147483648}"
export TPUF_FOYER_BLOCK_SIZE_BYTES="${TPUF_FOYER_BLOCK_SIZE_BYTES:-1048576}"
# llama.cpp's active libllama sequence state compresses poorly; zstd mostly
# burns warm-path latency. Override explicitly for compression experiments.
export TPUF_COMPRESS="${TPUF_COMPRESS:-none}"
export TPUF_BENCH_BORROWED_LOAD="${TPUF_BENCH_BORROWED_LOAD:-1}"

DAEMON_PID=""
cleanup() {
  if [[ -n "${DAEMON_PID}" ]]; then
    kill "${DAEMON_PID}" >/dev/null 2>&1 || true
    wait "${DAEMON_PID}" >/dev/null 2>&1 || true
    DAEMON_PID=""
  fi
}
trap cleanup EXIT

if [[ ! -x "${LLAMA_BIN}" ]]; then
  echo "error: llama-tensorpuffer-bench not found or not executable: ${LLAMA_BIN}" >&2
  echo "build with: cmake --build build-rtx-tpuf --target llama-tensorpuffer-bench -j" >&2
  exit 1
fi

if [[ ! -f "${MODEL}" ]]; then
  echo "error: model file not found: ${MODEL}" >&2
  exit 1
fi

if command -v curl >/dev/null 2>&1; then
  if ! curl -fsS "${TPUF_S3_ENDPOINT}/minio/health/live" >/dev/null 2>&1; then
    echo "warning: MinIO health endpoint did not respond at ${TPUF_S3_ENDPOINT}" >&2
  fi
fi

mkdir -p "${OUT_DIR}/prompts" "${OUT_DIR}/cold" "${OUT_DIR}/warm"

if [[ "${TPUF_MODE}" == "M1" ]]; then
  if [[ ! -x "${TPUF_DAEMON_BIN}" ]]; then
    echo "error: tp-puffer-shm-daemon not found or not executable: ${TPUF_DAEMON_BIN}" >&2
    echo "build with: cargo build -p tp-puffer-shm --release --bin tp-puffer-shm-daemon" >&2
    exit 1
  fi
  TPUF_REMOTE_BASE="${TPUF_KVBM_REMOTE_PREFIX:-${RUN_ID}-llamacpp}"
else
  unset TPUF_KVBM_REMOTE_PREFIX
fi

python3 - "${OUT_DIR}/prompts" "${N}" <<'PY'
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
n = int(sys.argv[2])
base = (
    "A careful tensor cache engineer documents every timing edge. "
    "The engineer records cold prefill, warm load, import, and final decode. "
    "Every result must be reproducible from logs, prompts, and JSON summaries. "
)
questions = [
    "Tell a one-sentence story about Sir Tensor guarding a bridge while counting three falling stars.",
    "Explain why a warm KV load must be measured separately from cold prefill.",
    "Summarize why temporary benchmark logs need durable artifact copies.",
    "Describe a tiny llama carrying a cache block across an object-store river.",
    "State why CPU, GPU, and Mac rows must never be merged.",
    "Explain the difference between a stash hit and a full engine integration.",
    "Write a concise note about retrying after a transient MinIO failure.",
    "Describe why a branch-local script is better than a remembered command.",
]
for i in range(n):
    # Keep this under llama.cpp's per-sequence context in the bench
    # binary. With -c 4096 and n_seq_max=4, each seq gets 1024 tokens.
    prompt = base * 18 + "Now answer: " + questions[i % len(questions)]
    (out / f"p{i + 1}.txt").write_text(prompt, encoding="utf-8")
PY

start_m1_pair_daemon() {
  local i="$1"
  local cold_prefix="${TPUF_REMOTE_BASE}-cold-${i}"
  local warm_prefix="${TPUF_REMOTE_BASE}-warm-${i}"
  local daemon_log="${OUT_DIR}/daemon-pair-${i}.log"
  local arena_path="${OUT_DIR}/arena-pair-${i}.bin"

  echo "[m1] starting pair daemon for p${i}: ${cold_prefix} + ${warm_prefix}" >&2
  env \
    TPUF_FOYER_SSD_DIR="${OUT_DIR}/daemon-foyer-pair-${i}" \
    TPUF_PUFFER_SHM_ARENA_PATH="${arena_path}" \
    TPUF_PUFFER_SHM_ARENA_BYTES="${TPUF_PUFFER_SHM_ARENA_BYTES:-2147483648}" \
    "${TPUF_DAEMON_BIN}" \
      --prefix "${cold_prefix}" \
      --prefix "${warm_prefix}" \
      >"${daemon_log}" 2>&1 &
  DAEMON_PID="$!"
  sleep 0.5
  if ! kill -0 "${DAEMON_PID}" >/dev/null 2>&1; then
    echo "error: tp-puffer-shm-daemon exited early; see ${daemon_log}" >&2
    return 1
  fi
}

run_one() {
  local phase="$1"
  local i="$2"
  local skip_stash="$3"
  local prompt_file="${OUT_DIR}/prompts/p${i}.txt"
  local stdout_file="${OUT_DIR}/${phase}/p${i}.stdout"
  local stderr_file="${OUT_DIR}/${phase}/p${i}.stderr"

  echo "[${phase}] p${i} -> ${stdout_file}" >&2
  local foyer_dir="${OUT_DIR}/foyer-${phase}-${i}"
  if [[ "${TPUF_MODE}" == "M0" ]]; then
    # Keep the restart probe on one Foyer directory. This still may fall
    # through to S3 because M0 RAM entries do not survive process exit
    # unless explicitly restored/evicted to disk.
    foyer_dir="${OUT_DIR}/foyer-pair-${i}"
  fi
  local run_env=(
    TPUF_FOYER_SSD_DIR="${foyer_dir}"
    TPUF_BENCH_SKIP_STASH="${skip_stash}"
  )
  if [[ "${TPUF_MODE}" == "M1" ]]; then
    local remote_prefix="${TPUF_REMOTE_BASE}-${phase}-${i}"
    run_env+=(TPUF_KVBM_REMOTE_PREFIX="${remote_prefix}")
    run_env+=(TPUF_PUFFER_SHM_ARENA_PATH="${OUT_DIR}/arena-pair-${i}.bin")
  fi
  local rc=0
  env \
    "${run_env[@]}" \
    "${LLAMA_BIN}" \
      -m "${MODEL}" \
      -f "${prompt_file}" \
      -n "${MAX_TOKENS}" \
      -c "${CTX}" \
      -t "${THREADS}" \
      -ngl "${N_GPU_LAYERS}" \
      >"${stdout_file}" 2>"${stderr_file}" || rc=$?
  return "${rc}"
}

if [[ "${TPUF_MODE}" == "M1" ]]; then
  for i in $(seq 1 "${N}"); do
    start_m1_pair_daemon "${i}"
    run_one cold "${i}" 0
    run_one warm "${i}" 1
    cleanup
  done
else
  for i in $(seq 1 "${N}"); do
    run_one cold "${i}" 0
  done

  for i in $(seq 1 "${N}"); do
    run_one warm "${i}" 1
  done
fi

python3 - "${OUT_DIR}" "${N}" "${TPUF_MODE}" "${DEVICE_LABEL}" "${TPUF_M0_REPORT_CROSS_PROCESS}" <<'PY'
import json
import math
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
n = int(sys.argv[2])
mode = sys.argv[3]
device_label = sys.argv[4]
m0_report_cross_process = sys.argv[5].lower() in {"1", "true", "yes", "on"}

def nearest_rank(values, pct):
    values = sorted(values)
    if not values:
        return None
    idx = max(0, min(len(values) - 1, math.ceil((pct / 100.0) * len(values)) - 1))
    return values[idx]

def read_json_line(path):
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        if obj.get("event") == "tpuf_kvbm_smoke_ok":
            return obj
    raise RuntimeError(f"no tpuf_kvbm_smoke_ok JSON line in {path}")

rows = []
for i in range(1, n + 1):
    cold = read_json_line(out / "cold" / f"p{i}.stdout")
    warm = read_json_line(out / "warm" / f"p{i}.stdout")
    if mode == "M0" and not m0_report_cross_process:
        measured = cold
        warm_kind = "m0_embedded_ram_hot"
    else:
        measured = warm
        warm_kind = "cross_process_restart_probe" if mode == "M0" else "m1_sidecar_pair"
    row = {
        "i": i,
        "tokens": int(measured["prefix_tokens"]),
        "cold_prefill_ms": float(cold["prefill_us"]) / 1000.0,
        "warm_kind": warm_kind,
        "warm_load_ms": float(measured["load_us"]) / 1000.0,
        "warm_import_ms": float(measured["import_us"]) / 1000.0,
        "warm_total_ms": float(measured["warm_total_us"]) / 1000.0,
        "state_mb": float(measured["loaded_bytes"]) / 1024.0 / 1024.0,
        "continuation_decode_ok": bool(measured["continuation_decode_ok"]),
    }
    if mode == "M0":
        restart_total_ms = float(warm["warm_total_us"]) / 1000.0
        row["restart_probe_warm_load_ms"] = float(warm["load_us"]) / 1000.0
        row["restart_probe_warm_import_ms"] = float(warm["import_us"]) / 1000.0
        row["restart_probe_warm_total_ms"] = restart_total_ms
        row["restart_probe_x_gain"] = row["cold_prefill_ms"] / restart_total_ms if restart_total_ms else None
    row["x_gain"] = row["cold_prefill_ms"] / row["warm_total_ms"] if row["warm_total_ms"] else None
    rows.append(row)

tokens = [r["tokens"] for r in rows]
cold_prefill = [r["cold_prefill_ms"] for r in rows]
warm_total = [r["warm_total_ms"] for r in rows]
x_gain = [r["x_gain"] for r in rows if r["x_gain"] is not None]

summary = {
    "run_id": out.name,
    "run_dir": str(out),
    "engine": "llama.cpp",
    "direction": "B",
    "mode": f"{mode} {device_label}",
    "warm_kind": rows[0]["warm_kind"] if rows else None,
    "note": (
        "M0 headline is embedded same-process RAM-hot. restart_probe_* fields are separate-process S3 visibility diagnostics."
        if mode == "M0" and not m0_report_cross_process
        else None
    ),
    "n": n,
    "tokens_min": min(tokens) if tokens else None,
    "tokens_p50": nearest_rank(tokens, 50),
    "tokens_max": max(tokens) if tokens else None,
    "cold_prefill_ms_p50": nearest_rank(cold_prefill, 50),
    "cold_prefill_ms_p95": nearest_rank(cold_prefill, 95),
    "warm_total_ms_p50": nearest_rank(warm_total, 50),
    "warm_total_ms_p95": nearest_rank(warm_total, 95),
    "x_gain_p50": nearest_rank(x_gain, 50),
    "x_gain_mean": sum(x_gain) / len(x_gain) if x_gain else None,
    "all_continuation_decode_ok": all(r["continuation_decode_ok"] for r in rows),
    "rows": rows,
}

(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

echo "summary: ${OUT_DIR}/summary.json" >&2
