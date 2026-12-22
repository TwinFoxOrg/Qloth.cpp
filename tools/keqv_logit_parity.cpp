// qloth k_eq_v logit parity harness (CPU or GPU, whatever backend libllama was built with).
// Runs the same chat-framed token sequence through the model under configs A and B in one process, prefilling
// n_prefill tokens in one batch and decoding the rest one token at a time (both cache paths), and compares the logits
// at the last 64 prefill positions (PARITY_EVAL_PREFILL) and every decoded position: max |dlogit|, mean/max KL(A || B),
// top-1 agreement, and the mean NLL of the text under A and B. On low-bit MoE models tiny rounding differences change the
// expert routing, so the KL between two stock configs is already large there: compare the NLL.
// A config is "keqv:fa:kv", e.g. 0:0:f32 (stock, no FA, fp32 KV = high-precision reference), 1:1:f16, 1:1:q8_0.
// PARITY_TEXT_FILE=<file> replaces the built-in text (long-context runs: n_prefill up to the text length).
//
// build: g++ -O2 -std=c++17 keqv_logit_parity.cpp -I<llama>/include -I<llama>/ggml/include -L<llama>/build/bin
//            -lllama -lggml -lggml-base -Wl,-rpath,<llama>/build/bin -o keqv_logit_parity
// usage: keqv_logit_parity <model.gguf> <A> <B> [n_prefill=192] [n_decode=64] [threads=8] [ngl=0]
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static const char * TEXT =
    "<|turn>user\nExplain, in English and then in Japanese, how a hash map handles collisions, and give a short Python "
    "example.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    "A hash map stores key-value pairs in an array of buckets. The bucket index is computed from the key's hash, so two "
    "different keys can land in the same bucket: this is a collision. The two classic strategies are separate chaining, "
    "where each bucket holds a small list of entries, and open addressing, where the map probes other slots (linear, "
    "quadratic or double hashing) until it finds a free one. Load factor matters: when the table gets too full, it is "
    "resized and every entry is rehashed.\n\n"
    "日本語で説明すると、ハッシュマップはキーのハッシュ値からバケットの位置を決めます。異なるキーが同じバケットに入ることを"
    "衝突と呼び、チェイン法ではバケットごとにリストを持ち、オープンアドレス法では空いている別のスロットを探します。\n\n"
    "```python\nclass ChainedMap:\n    def __init__(self, n=8):\n        self.buckets = [[] for _ in range(n)]\n\n"
    "    def put(self, key, value):\n        b = self.buckets[hash(key) % len(self.buckets)]\n        for i, (k, _) in enumerate(b):\n"
    "            if k == key:\n                b[i] = (key, value)\n                return\n        b.append((key, value))\n```\n"
    "For example, with 8 buckets, the integers 3 and 11 collide because 3 % 8 == 11 % 8 == 3.";

// logits compared at the last positions of the prefill
static const int N_EVAL_PREFILL = getenv("PARITY_EVAL_PREFILL") ? atoi(getenv("PARITY_EVAL_PREFILL")) : 64;

struct run_out {
    std::vector<std::vector<float>> logits;
    double t_s = 0;
};

static std::string text() {
    const char * f = getenv("PARITY_TEXT_FILE");
    if (!f) {
        return TEXT;
    }
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static bool run(const char * path, bool keqv, bool fa, ggml_type kv, int n_prefill, int n_decode, int threads, int ngl,
                std::vector<llama_token> & toks, run_out & out) {
    setenv("QLOTH_KEQV", keqv ? "1" : "0", 1);

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) {
        return false;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (toks.empty()) {
        const std::string t = text();
        toks.resize(t.size() + 16);
        const int n = llama_tokenize(vocab, t.c_str(), t.size(), toks.data(), toks.size(), true, true);
        toks.resize(std::max(n, 0));
    }
    const int n_total = std::min<int>(toks.size(), n_prefill + n_decode);
    n_prefill = std::min(n_prefill, n_total);

    auto cp = llama_context_default_params();
    cp.n_ctx           = (n_total + 255) / 256 * 256;
    cp.n_batch         = std::max(512, n_prefill);
    cp.n_ubatch        = 512;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k          = kv;
    cp.type_v          = kv;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return false;
    }

    out.logits.clear();
    llama_batch b = llama_batch_init(n_prefill, 0, 1);
    const int64_t t0 = ggml_time_us();
    int pos = 0;
    while (pos < n_total) {
        const int n = pos == 0 ? n_prefill : 1;
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i] = toks[pos + i];
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = pos > 0 || i >= n - N_EVAL_PREFILL;
        }
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed at %d\n", pos);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (b.logits[i]) {
                const float * l = llama_get_logits_ith(ctx, i);
                out.logits.emplace_back(l, l + n_vocab);
            }
        }
        pos += n;
    }
    out.t_s = (ggml_time_us() - t0) / 1e6;
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return true;
}

static void log_softmax(const std::vector<float> & x, std::vector<double> & y) {
    double mx = *std::max_element(x.begin(), x.end()), s = 0;
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) { s += std::exp((double) x[i] - mx); }
    const double lse = mx + std::log(s);
    for (size_t i = 0; i < x.size(); ++i) { y[i] = x[i] - lse; }
}

struct cfg {
    bool keqv = false, fa = true;
    ggml_type kv = GGML_TYPE_F16;
    std::string str;
};

static cfg parse_cfg(const char * s) {
    cfg c;
    char kv[16] = "f16";
    int keqv = 0, fa = 1;
    sscanf(s, "%d:%d:%15s", &keqv, &fa, kv);
    c.keqv = keqv != 0;
    c.fa   = fa != 0;
    if      (strcmp(kv, "f32")  == 0) { c.kv = GGML_TYPE_F32;  }
    else if (strcmp(kv, "f16")  == 0) { c.kv = GGML_TYPE_F16;  }
    else if (strcmp(kv, "q8_0") == 0) { c.kv = GGML_TYPE_Q8_0; }
    else if (strcmp(kv, "q4_0") == 0) { c.kv = GGML_TYPE_Q4_0; }
    else { fprintf(stderr, "unknown KV type %s\n", kv); exit(1); }
    c.str  = s;
    return c;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf A B [n_prefill=192] [n_decode=64] [threads=8] [ngl=0]   (A/B = keqv:fa:kv)\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    const cfg ca = parse_cfg(argv[2]);
    const cfg cb = parse_cfg(argv[3]);
    const int n_prefill = argc > 4 ? atoi(argv[4]) : 192;
    const int n_decode  = argc > 5 ? atoi(argv[5]) : 64;
    const int threads   = argc > 6 ? atoi(argv[6]) : 8;
    const int ngl       = argc > 7 ? atoi(argv[7]) : 0;

    llama_backend_init();
    std::vector<llama_token> toks;
    run_out a, b;
    if (!run(path, ca.keqv, ca.fa, ca.kv, n_prefill, n_decode, threads, ngl, toks, a) ||
        !run(path, cb.keqv, cb.fa, cb.kv, n_prefill, n_decode, threads, ngl, toks, b)) {
        fprintf(stderr, "run failed\n");
        return 1;
    }

    const int n = a.logits.size();
    double max_dl = 0, kl_sum = 0, kl_max = 0, kl_sum_dec = 0;
    int top1 = 0, n_dec = 0, n_nll = 0;
    double nll_a = 0, nll_b = 0, nll_d2 = 0;
    const int i_text = std::min<int>(toks.size(), n_prefill + n_decode) - n; // text position of the first compared logits
    std::vector<double> la, lb;
    for (int i = 0; i < n; ++i) {
        log_softmax(a.logits[i], la);
        log_softmax(b.logits[i], lb);
        if (i + 1 < n) {
            const llama_token next = toks[i_text + i + 1];
            nll_a -= la[next];
            nll_b -= lb[next];
            nll_d2 += (la[next] - lb[next]) * (la[next] - lb[next]);
            n_nll++;
        }
        double kl = 0;
        for (size_t j = 0; j < la.size(); ++j) {
            kl += std::exp(la[j]) * (la[j] - lb[j]);
            max_dl = std::max(max_dl, (double) std::fabs(a.logits[i][j] - b.logits[i][j]));
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
        if (i >= std::min(n_prefill, N_EVAL_PREFILL)) { kl_sum_dec += kl; n_dec++; }
        const auto ia = std::max_element(a.logits[i].begin(), a.logits[i].end()) - a.logits[i].begin();
        const auto ib = std::max_element(b.logits[i].begin(), b.logits[i].end()) - b.logits[i].begin();
        top1 += ia == ib;
    }
    printf("{\"A\": \"%s\", \"B\": \"%s\", \"n_compared\": %d, \"n_prefill\": %d, \"n_decode\": %d, "
           "\"nll_A\": %.5f, \"nll_B\": %.5f, \"nll_diff_stderr\": %.5f, \"max_abs_dlogit\": %.6g, \"kld_mean\": %.6g, \"kld_mean_decode\": %.6g, \"kld_max\": %.6g, \"top1_agree\": %.6f, "
           "\"t_A_s\": %.2f, \"t_B_s\": %.2f}\n",
           ca.str.c_str(), cb.str.c_str(), n, n_prefill, n_dec, nll_a / n_nll, nll_b / n_nll,
           std::sqrt(std::max(0.0, nll_d2 / n_nll - std::pow((nll_a - nll_b) / n_nll, 2)) / n_nll), max_dl, kl_sum / n, n_dec ? kl_sum_dec / n_dec : 0.0, kl_max,
           (double) top1 / n, a.t_s, b.t_s);
    llama_backend_free();
    return 0;
}
