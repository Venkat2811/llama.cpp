# Tensorpuffer KVBM integration for llama.cpp

This branch tracks the integration story between [tensorpuffer](https://github.com/Venkat2811/tensorpuffer) and `llama.cpp`. **No upstream `llama.cpp` source is modified yet** — the integration is currently an external add-on layered on top of the existing `llama_state_seq_get_data` / `llama_state_seq_set_data` C ABI that `llama.cpp` already ships.

## Two integration paths

### A. External Rust harness (works today, no patches)

A small Rust binary calls into `libllama.{dylib,so}` via `libloading` and wires the export/import calls into tensorpuffer's `TensorpufferKvStore` (foyer + S3).

- Crate: `tensorpuffer/crates/tp-llamacpp-harness` (M0; in-process foyer + S3).
- Build llama.cpp as a shared library so the harness can `dlopen` it:
  ```sh
  cmake -S . -B build -DBUILD_SHARED_LIBS=ON
  cmake --build build --target llama -j
  # produces build/src/libllama.{dylib,so}
  ```
- Set env for the harness:
  ```sh
  export TPUF_LLAMA_LIB_PATH=$PWD/build/src/libllama.dylib
  export TPUF_MODEL_PATH=$HOME/.cache/llama.cpp/qwen3-0.6b.gguf
  export TPUF_S3_ENDPOINT=http://localhost:9100
  export TPUF_S3_BUCKET=tpuf-llamacpp
  export TPUF_S3_ACCESS_KEY=minioadmin
  export TPUF_S3_SECRET_KEY=minioadmin
  export TPUF_S3_FORCE_PATH_STYLE=1
  ```
- The harness drives prefill via `LlamaStateRuntime::warmup_sequence` then exports state, hashes the prompt prefix, stashes via `KvbmHandle`-style API, and on a matching prefix imports the stashed bytes back into a fresh sequence.

This path is good for: experiments, benchmarking, building new harness binaries that aren't `llama-server`.

### B. C ABI library — `libtensorpuffer.{dylib,so}` (Direction B, just shipped)

A separate Rust crate `tp-cabi` builds a cdylib that exposes a small C ABI:

```c
#include "tensorpuffer.h"

tpuf_handle_t* h = tpuf_init_from_env();

// after a prefill on seq_id...
size_t state_size = llama_state_seq_get_size(ctx, seq_id);
std::vector<uint8_t> state(state_size);
llama_state_seq_get_data(ctx, state.data(), state.size(), seq_id);
tpuf_stash_prefix(h, model_id, token_ids.data(), token_ids.size(),
                  state.data(), state.size());

// before a new request that might hit a stashed prefix...
std::vector<uint8_t> buf(MAX_STATE_SIZE);
int64_t got = tpuf_try_load_prefix(h, model_id, prefix_tokens.data(),
                                   prefix_tokens.size(),
                                   buf.data(), buf.size());
if (got > 0) {
    llama_state_seq_set_data(ctx, buf.data(), got, seq_id);
    // skip prefill for matched prefix
} else if (got < -1) {
    // buffer too small; required size = -got
    buf.resize(-got);
    got = tpuf_try_load_prefix(h, model_id, prefix_tokens.data(),
                               prefix_tokens.size(), buf.data(), buf.size());
    if (got > 0) {
        llama_state_seq_set_data(ctx, buf.data(), got, seq_id);
    }
}
```

To wire this into `llama-server`, patch the request-routing path to call `tpuf_try_load_prefix` before scheduling a prefill, and `tpuf_stash_prefix` after a successful prefill completes. **That patch is not yet in this branch** — it's the next piece of work, tracked under `tp-external-integrations/patches/inference-engines/llama.cpp/` in the tensorpuffer repo.

Build the cdylib:
```sh
cd path/to/tensorpuffer
cargo build -p tp-cabi --release
# produces target/release/libtensorpuffer.{dylib,so}
```

Header is at `crates/tp-cabi/include/tensorpuffer.h`.

## What's planned for THIS branch

The `feat/tensorpuffer-kvbm` branch on `Venkat2811/llama.cpp` is the staging ground for:

1. (Optional) build-system tweaks if `BUILD_SHARED_LIBS=ON` defaults change upstream.
2. (Future) a minimal in-tree patch to `llama-server.cpp` adding the `tpuf_*` calls behind a CMake option (e.g. `-DLLAMA_TENSORPUFFER=ON`), with a runtime env switch so it's a no-op when `libtensorpuffer.dylib` isn't loaded.
3. (Future) `examples/tensorpuffer-bench/` showing a side-by-side cold-vs-warm prefill timing comparison.

Until those land, this branch is essentially a bookmark on the upstream commit we last validated against (currently `beb42fffa`).

## ABI compatibility

The C ABI version is reported by `tpuf_abi_version()` packed as `(major << 16) | minor`. v1.0 covers the four-symbol surface above. Anything additional will bump minor; anything breaking will bump major and require a recompile.

The `llama.cpp` symbols we depend on (`llama_state_seq_get_data` / `llama_state_seq_set_data` / `llama_state_seq_get_size`) have been stable across recent upstream commits; the tracking matrix lives in `tensorpuffer/crates/tp-node/src/llamacpp_abi.rs::COMPAT_MATRIX`.
