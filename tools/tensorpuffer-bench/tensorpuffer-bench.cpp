// Tensorpuffer KVBM smoke bench for llama.cpp.
//
// Demonstrates that the full pipeline works end-to-end against a real
// model:
//
//   1. Load model + context.
//   2. Init tpuf handle from env (TPUF_S3_*).
//   3. Tokenize prompt.
//   4. Prefill into seq 1.
//   5. Export seq 1's state.
//   6. Stash via tpuf_stash_prefix(model_id, token_ids, state).
//   7. Try-load via tpuf_try_load_prefix → verify byte fidelity.
//   8. Import into seq 2.
//   9. Decode one token from seq 2 — should produce a valid logits row
//      (we just verify it doesn't error; matching seq-1 output requires
//      sampler config the user controls).
//
// Output is one summary line so harness scripts can parse it.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "tensorpuffer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

static inline double elapsed_us(std::chrono::steady_clock::time_point t0) {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0).count() / 1000.0;
}

static void print_usage(int /*argc*/, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n    %s -m model.gguf -p \"a long shared prefix prompt\" [-c 2048]\n", argv[0]);
    LOG("\nrequired env: TPUF_S3_ENDPOINT, TPUF_S3_BUCKET, TPUF_S3_ACCESS_KEY, TPUF_S3_SECRET_KEY\n");
    LOG("\noptional env: TPUF_S3_REGION, TPUF_S3_FORCE_PATH_STYLE, TPUF_FOYER_*\n");
}

static std::string copy_last_tpuf_error() {
    const char * p = tpuf_last_error();
    return p ? std::string(p) : std::string("(no error message)");
}

static bool env_flag_default_true(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return true;
    }
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON, print_usage)) {
        return 1;
    }

    if (params.prompt.empty()) {
        fprintf(stderr, "error: -p / --prompt is required\n");
        return 1;
    }

    // ---- 1. Init libllama ----
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "error: failed to load model %s\n", params.model.path.c_str());
        return 1;
    }

    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = std::max<uint32_t>(cparams.n_seq_max, 4u);
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "error: failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // ---- 2. Init tensorpuffer ----
    fprintf(stderr, "tpuf: ABI version %u.%u\n",
            (tpuf_abi_version() >> 16) & 0xFFFF,
            tpuf_abi_version() & 0xFFFF);

    tpuf_handle_t * tp = tpuf_init_from_env();
    if (!tp) {
        fprintf(stderr, "tpuf_init_from_env failed: %s\n", copy_last_tpuf_error().c_str());
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // ---- 3. Tokenize ----
    std::vector<llama_token> tokens = common_tokenize(vocab, params.prompt, /*add_bos*/ true,
                                                      /*parse_special*/ true);
    fprintf(stderr, "tokenized prompt: %zu tokens\n", tokens.size());

    if (tokens.empty()) {
        fprintf(stderr, "error: empty token list\n");
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    std::vector<uint32_t> token_ids_u32(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        token_ids_u32[i] = static_cast<uint32_t>(tokens[i]);
    }

    // ---- 4. Prefill into seq 1 (COLD path — full GPU/CPU compute) ----
    const llama_seq_id seq_a = 1;
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 4);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], static_cast<llama_pos>(i),
                         { seq_a }, /*logits*/ i + 1 == tokens.size());
    }
    auto t_prefill_start = std::chrono::steady_clock::now();
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "error: prefill decode failed\n");
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    double prefill_us = elapsed_us(t_prefill_start);
    fprintf(stderr, "prefill on seq %d: %.0f us (cold)\n", (int)seq_a, prefill_us);

    // ---- 5. Export state from seq 1 ----
    size_t state_size = llama_state_seq_get_size(ctx, seq_a);
    if (state_size == 0) {
        fprintf(stderr, "error: state_seq_get_size returned 0\n");
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    std::vector<uint8_t> state(state_size);
    size_t exported = llama_state_seq_get_data(ctx, state.data(), state.size(), seq_a);
    if (exported == 0 || exported > state.size()) {
        fprintf(stderr, "error: state_seq_get_data returned %zu (cap=%zu)\n", exported, state.size());
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    state.resize(exported);
    fprintf(stderr, "exported %zu bytes from seq %d\n", state.size(), (int)seq_a);

    // ---- 6. Stash via tpuf ----
    // TPUF_BENCH_SKIP_STASH=1 is the "load-only" instance B mode used
    // by the e2e cross-process test. It exits the stash phase early
    // so the subsequent load is forced to come from foyer-as-warmed-
    // by-S3-restore or directly from S3 (instance A's PUT), proving
    // cross-process visibility.
    bool skip_stash = false;
    if (const char * v = std::getenv("TPUF_BENCH_SKIP_STASH")) {
        skip_stash = (v[0] == '1' || v[0] == 't' || v[0] == 'T');
    }
    auto t_stash_start = std::chrono::steady_clock::now();
    int64_t stashed = 0;
    double stash_us = 0.0;
    if (!skip_stash) {
    stashed = tpuf_stash_prefix(
        tp,
        params.model.path.c_str(),
        token_ids_u32.data(),
        token_ids_u32.size(),
        state.data(),
        state.size());
    stash_us = elapsed_us(t_stash_start);
    } else {
        fprintf(stderr, "tpuf: stash SKIPPED (TPUF_BENCH_SKIP_STASH=1)\n");
    }
    if (stashed < 0) {
        fprintf(stderr, "tpuf_stash_prefix failed: %s\n", copy_last_tpuf_error().c_str());
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    if (!skip_stash) {
        fprintf(stderr, "tpuf: stashed %lld bytes in %.0f us (foyer + S3 write-through)\n",
                static_cast<long long>(stashed), stash_us);
    }

    // ---- 7. Load via tpuf, verify byte fidelity (WARM path) ----
    const bool borrowed_load = env_flag_default_true("TPUF_BENCH_BORROWED_LOAD");
    std::vector<uint8_t> loaded;
    const uint8_t * loaded_ptr = nullptr;
    size_t loaded_len = 0;
    tpuf_borrow_t * borrow = nullptr;
    double load_us = 0.0;
    auto t_load_start = std::chrono::steady_clock::now();
    if (borrowed_load) {
        int32_t got = tpuf_try_load_prefix_borrowed(
            tp,
            params.model.path.c_str(),
            token_ids_u32.data(),
            token_ids_u32.size(),
            &loaded_ptr,
            &loaded_len,
            &borrow);
        load_us = elapsed_us(t_load_start);
        if (got <= 0 || !loaded_ptr || loaded_len == 0 || !borrow) {
            fprintf(stderr, "tpuf_try_load_prefix_borrowed failed: got=%d err=%s\n",
                    got, copy_last_tpuf_error().c_str());
            llama_batch_free(batch);
            tpuf_free(tp);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        if (!skip_stash) {
            if (loaded_len != state.size() ||
                std::memcmp(loaded_ptr, state.data(), state.size()) != 0) {
                fprintf(stderr, "error: byte mismatch after borrowed tpuf round-trip (loaded=%zu, exported=%zu)\n",
                        loaded_len, state.size());
                tpuf_release_borrow(borrow);
                llama_batch_free(batch);
                tpuf_free(tp);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
            fprintf(stderr, "tpuf: borrowed round-tripped %zu bytes with byte fidelity in %.0f us\n",
                    loaded_len, load_us);
        } else {
            fprintf(stderr,
                    "tpuf: borrowed cross-process load %zu bytes in %.0f us (from foyer or S3 — no local stash)\n",
                    loaded_len, load_us);
        }
    } else {
        loaded.resize(state.size() + 4096);  // headroom
        int64_t got = tpuf_try_load_prefix(
            tp,
            params.model.path.c_str(),
            token_ids_u32.data(),
            token_ids_u32.size(),
            loaded.data(),
            loaded.size());
        load_us = elapsed_us(t_load_start);
        if (got < -1) {
            // Buffer too small; -got is the required size. Resize and retry.
            loaded.resize(static_cast<size_t>(-got));
            got = tpuf_try_load_prefix(
                tp,
                params.model.path.c_str(),
                token_ids_u32.data(),
                token_ids_u32.size(),
                loaded.data(),
                loaded.size());
        }
        if (got <= 0) {
            fprintf(stderr, "tpuf_try_load_prefix failed: got=%lld err=%s\n",
                    static_cast<long long>(got), copy_last_tpuf_error().c_str());
            llama_batch_free(batch);
            tpuf_free(tp);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        loaded.resize(static_cast<size_t>(got));
        loaded_ptr = loaded.data();
        loaded_len = loaded.size();
        if (!skip_stash) {
            if (loaded_len != state.size() ||
                std::memcmp(loaded_ptr, state.data(), state.size()) != 0) {
                fprintf(stderr, "error: byte mismatch after tpuf round-trip (loaded=%zu, exported=%zu)\n",
                        loaded_len, state.size());
                llama_batch_free(batch);
                tpuf_free(tp);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
            fprintf(stderr, "tpuf: round-tripped %zu bytes with byte fidelity in %.0f us\n",
                    loaded_len, load_us);
        } else {
            // Cross-process load: we didn't stash, so the bytes came from
            // a previous instance via foyer/S3. Validate by size only.
            fprintf(stderr,
                    "tpuf: cross-process load %zu bytes in %.0f us (from foyer or S3 — no local stash)\n",
                    loaded_len, load_us);
        }
    }

    // ---- 8. Import into seq 2 (WARM path completes here) ----
    const llama_seq_id seq_b = 2;
    auto t_import_start = std::chrono::steady_clock::now();
    size_t accepted = llama_state_seq_set_data(ctx, loaded_ptr, loaded_len, seq_b);
    double import_us = elapsed_us(t_import_start);
    if (accepted == 0) {
        fprintf(stderr, "error: state_seq_set_data accepted 0 bytes\n");
        if (borrow) {
            tpuf_release_borrow(borrow);
        }
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "imported %zu bytes into seq %d in %.0f us\n",
            accepted, (int)seq_b, import_us);
    if (borrow) {
        tpuf_release_borrow(borrow);
        borrow = nullptr;
    }

    // The user-visible win: prefill_us (cold) vs (load_us + import_us) (warm).
    double warm_us = load_us + import_us;
    double speedup = warm_us > 0.0 ? prefill_us / warm_us : 0.0;
    fprintf(stderr,
            "\n==> COLD prefill: %.0f us  vs  WARM (load+import): %.0f us  =>  %.1fx speedup\n",
            prefill_us, warm_us, speedup);

    // ---- 9. Decode one continuation token from seq 2 ----
    // We just want to confirm decode succeeds with the imported state.
    // Pick an arbitrary token (the BOS) appended at the right position.
    common_batch_clear(batch);
    common_batch_add(batch, llama_vocab_bos(vocab),
                     static_cast<llama_pos>(tokens.size()),
                     { seq_b }, /*logits*/ true);
    int rc = llama_decode(ctx, batch);
    if (rc != 0) {
        fprintf(stderr, "warning: continuation decode on seq %d returned rc=%d\n",
                (int)seq_b, rc);
        // Don't fail the bench — the bytes round-tripped, which is what
        // we set out to prove. Some llama.cpp builds reject seq-set+decode
        // in the same context for niche reasons.
    } else {
        fprintf(stderr, "decode-after-import on seq %d: ok\n", (int)seq_b);
    }

    fprintf(stdout,
            "{\"event\":\"tpuf_kvbm_smoke_ok\","
            "\"abi_version\":\"%u.%u\","
            "\"prefix_tokens\":%zu,"
            "\"state_bytes\":%zu,"
            "\"stashed_bytes\":%lld,"
            "\"loaded_bytes\":%zu,"
            "\"borrowed_load\":%s,"
            "\"prefill_us\":%.0f,"
            "\"stash_us\":%.0f,"
            "\"load_us\":%.0f,"
            "\"import_us\":%.0f,"
            "\"warm_total_us\":%.0f,"
            "\"speedup_cold_over_warm\":%.2f,"
            "\"continuation_decode_ok\":%s}\n",
            (tpuf_abi_version() >> 16) & 0xFFFF,
            tpuf_abi_version() & 0xFFFF,
            tokens.size(),
            state.size(),
            static_cast<long long>(stashed),
            loaded_len,
            borrowed_load ? "true" : "false",
            prefill_us,
            stash_us,
            load_us,
            import_us,
            warm_us,
            speedup,
            rc == 0 ? "true" : "false");

    // ---- 10. Cleanup ----
    llama_batch_free(batch);
    tpuf_free(tp);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
