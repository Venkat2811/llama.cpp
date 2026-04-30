# `llama-tensorpuffer-bench`

Smoke bench that proves a `llama.cpp` sequence's KV state can round-trip through tensorpuffer with byte fidelity, end-to-end against a live MinIO/S3 backend.

## What it does

1. Loads a model + creates a context.
2. Initializes a tensorpuffer handle from env (`tpuf_init_from_env`).
3. Tokenizes the prompt and prefills it into sequence 1.
4. Exports sequence 1's state via `llama_state_seq_get_data`.
5. Stashes that blob via `tpuf_stash_prefix(model_id, token_ids, state)`.
6. Reads it back via `tpuf_try_load_prefix` and asserts byte fidelity.
7. Imports the bytes into sequence 2 via `llama_state_seq_set_data`.
8. Runs one continuation decode on sequence 2 to confirm the import is usable.

Emits one JSON-line summary on `stdout`; verbose progress on `stderr`.

## Build

You need both `libllama` (shared) and `libtensorpuffer` (cdylib from the `tp-cabi` crate). Build the latter first:

```sh
cd path/to/tensorpuffer
cargo build -p tp-cabi --release
# produces target/release/libtensorpuffer.{dylib,so}
```

Then build llama.cpp with the integration enabled:

```sh
cd path/to/llama.cpp
cmake -S . -B build \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_TENSORPUFFER=ON \
  -DLLAMA_TENSORPUFFER_INCLUDE_DIR=$PWD/../tensorpuffer/crates/tp-cabi/include \
  -DLLAMA_TENSORPUFFER_LIB=$PWD/../tensorpuffer/target/release/libtensorpuffer.dylib
cmake --build build --target llama-tensorpuffer-bench -j
```

## Run

The bench needs S3-compatible storage. The simplest dev path is MinIO via Docker (already used by tensorpuffer's other benches):

```sh
export TPUF_S3_ENDPOINT=http://localhost:9100
export TPUF_S3_REGION=us-east-1
export TPUF_S3_BUCKET=tpuf-llamacpp-bench
export TPUF_S3_ACCESS_KEY=minioadmin
export TPUF_S3_SECRET_KEY=minioadmin
export TPUF_S3_FORCE_PATH_STYLE=1
export TPUF_FOYER_RAM_BYTES=$((512 * 1024 * 1024))
export TPUF_FOYER_SSD_BYTES=$((2 * 1024 * 1024 * 1024))
export TPUF_FOYER_SSD_DIR=/tmp/tpuf-llamacpp-bench-foyer
export TPUF_FOYER_BLOCK_SIZE_BYTES=$((1 * 1024 * 1024))

./build/bin/llama-tensorpuffer-bench \
  -m ~/.cache/llama.cpp/qwen3-0.6b.gguf \
  -c 2048 \
  -p "The quick brown fox jumps over the lazy dog. " \
     "The quick brown fox jumps over the lazy dog. " \
     "The quick brown fox jumps over the lazy dog."
```

If `libtensorpuffer.dylib` isn't on the runtime search path, copy it next to the executable (or use `DYLD_LIBRARY_PATH` on macOS / `LD_LIBRARY_PATH` on Linux).

## Expected output (success)

```
tpuf: ABI version 1.0
tokenized prompt: 33 tokens
prefill on seq 1: ok
exported 1234567 bytes from seq 1
tpuf: stashed 1234567 bytes
tpuf: round-tripped 1234567 bytes with byte fidelity
imported 1234567 bytes into seq 2
decode-after-import on seq 2: ok
{"event":"tpuf_kvbm_smoke_ok","abi_version":"1.0","prefix_tokens":33,"state_bytes":1234567,"stashed_bytes":1234567,"loaded_bytes":1234567,"continuation_decode_ok":true}
```

The exact byte counts vary with model size and prompt length; the load + bytes-match assertions are the actual gates.

## What this proves and what it doesn't

**Proves**: tensorpuffer can stash and restore a llama.cpp sequence's KV state through foyer + S3 with byte fidelity, and the imported state is usable for continuation decode.

**Does not prove**: prefill-skip cost savings (this bench has no second engine, no shared-prefix workload, and no warm-vs-cold timing). That's the next bench — we'd run two requests sharing a long prefix and measure the second one's TTFT against a baseline run.

The integration plumbing in `tools/tensorpuffer-bench/` is the foundation; the prefill-skip benchmark is the follow-up that demonstrates the actual user-visible win.
