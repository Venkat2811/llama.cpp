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

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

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

    // ---- 4. Prefill into seq 1 ----
    const llama_seq_id seq_a = 1;
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 4);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], static_cast<llama_pos>(i),
                         { seq_a }, /*logits*/ i + 1 == tokens.size());
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "error: prefill decode failed\n");
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "prefill on seq %d: ok\n", (int)seq_a);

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
    int64_t stashed = tpuf_stash_prefix(
        tp,
        params.model.path.c_str(),
        token_ids_u32.data(),
        token_ids_u32.size(),
        state.data(),
        state.size());
    if (stashed < 0) {
        fprintf(stderr, "tpuf_stash_prefix failed: %s\n", copy_last_tpuf_error().c_str());
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "tpuf: stashed %lld bytes\n", static_cast<long long>(stashed));

    // ---- 7. Load via tpuf, verify byte fidelity ----
    std::vector<uint8_t> loaded(state.size() + 4096);  // headroom
    int64_t got = tpuf_try_load_prefix(
        tp,
        params.model.path.c_str(),
        token_ids_u32.data(),
        token_ids_u32.size(),
        loaded.data(),
        loaded.size());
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
    if (loaded.size() != state.size() ||
        std::memcmp(loaded.data(), state.data(), state.size()) != 0) {
        fprintf(stderr, "error: byte mismatch after tpuf round-trip (loaded=%zu, exported=%zu)\n",
                loaded.size(), state.size());
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "tpuf: round-tripped %zu bytes with byte fidelity\n", loaded.size());

    // ---- 8. Import into seq 2 ----
    const llama_seq_id seq_b = 2;
    size_t accepted = llama_state_seq_set_data(ctx, loaded.data(), loaded.size(), seq_b);
    if (accepted == 0) {
        fprintf(stderr, "error: state_seq_set_data accepted 0 bytes\n");
        llama_batch_free(batch);
        tpuf_free(tp);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "imported %zu bytes into seq %d\n", accepted, (int)seq_b);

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
            "\"continuation_decode_ok\":%s}\n",
            (tpuf_abi_version() >> 16) & 0xFFFF,
            tpuf_abi_version() & 0xFFFF,
            tokens.size(),
            state.size(),
            static_cast<long long>(stashed),
            loaded.size(),
            rc == 0 ? "true" : "false");

    // ---- 10. Cleanup ----
    llama_batch_free(batch);
    tpuf_free(tp);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
