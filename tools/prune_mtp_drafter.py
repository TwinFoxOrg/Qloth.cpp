#!/usr/bin/env python3
"""Gemma-4 MTP drafter lm_head vocabulary pruning (CPU only).

The gemma4-assistant drafter ties its lm_head to `token_embd.weight`, and that tensor is
output-only (draft inputs are embedded with the *target's* tok_embd). Keeping only the
top-N token rows therefore shrinks the per-draft-step read (272 MiB of 425 MiB at 262k)
without touching the target model, so greedy speculative output is unchanged.

Subcommands
  rank   build a balanced (JA/EN/Code/Math/Tool/Agent) token ranking from local model outputs,
         report held-out coverage, write ranking .npy (full permutation of the vocab)
  prune  slice token_embd rows (raw bytes, no requant) to the top-N of a ranking and store the
         row -> token-id map as the I64 tensor `masked_embd_ordering`
  oov    OOV rate of token-id lists (JSON {name: [ids...]}) against top-N of a ranking

Needs llama.cpp/patches/qloth_drafter_vocab_prune.patch to load pruned GGUFs.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GGUF_PY = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "llama.cpp")) / "gguf-py"
if GGUF_PY.exists():
    sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402

N_VOCAB = 262144
DOMAIN_MAP = {"ja": "ja", "math": "math", "code": "code", "tool": "tool", "ifeval": "en", "agent": "agent"}
DOMAINS = ["ja", "en", "code", "math", "tool", "agent"]
TOKEN_TYPE_CONTROL, TOKEN_TYPE_BYTE = 3, 6
HF_DATA = Path(os.environ.get("QLOTH_RANK_DATA_DIR", str(ROOT / "data")))


def _is_heldout(key: str) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0


def load_sequences(tokenizer_json: Path) -> list[tuple[str, str, np.ndarray]]:
    """(domain, key, token_ids) for model-generated outputs; deduped across HF snapshots."""
    import pandas as pd

    seqs: dict[tuple, tuple[str, str, np.ndarray]] = {}
    files = sorted(glob.glob(str(HF_DATA / "**/*.parquet"), recursive=True))
    for f in files:
        d = pd.read_parquet(f, columns=None)
        if "out_ids" not in d.columns:
            continue
        kcol = d["k"] if "k" in d.columns else d.get("kind", pd.Series([0] * len(d)))
        for rid, dom, k, out in zip(d["id"], d["domain"], kcol, d["out_ids"]):
            dom = DOMAIN_MAP.get(dom)
            if dom is None or len(out) == 0:
                continue
            key = (rid, str(k), len(out))
            if key not in seqs:
                seqs[key] = (dom, rid, np.asarray(out, dtype=np.int64))

    # agent trajectories: assistant turns only (what the model itself writes)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    agent_files = sorted(glob.glob(str(HF_DATA / "**/agent*.jsonl"), recursive=True))
    seen_agent: set[str] = set()
    for f in agent_files:
        for line in open(f, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for j, m in enumerate(rec.get("messages", [])):
                if m.get("role") != "assistant" or not m.get("content"):
                    continue
                txt = m["content"]
                h = hashlib.md5(txt.encode()).hexdigest()
                if h in seen_agent:
                    continue
                seen_agent.add(h)
                ids = tok.encode(txt, add_special_tokens=False).ids
                key = f"{rec.get('id', f)}#{rec.get('attempt', 0)}"
                seqs[(key, j, len(ids))] = ("agent", key, np.asarray(ids, dtype=np.int64))
    return list(seqs.values())


def cmd_rank(a: argparse.Namespace) -> None:
    r = gguf.GGUFReader(a.gguf)
    ttype = np.asarray(r.fields["tokenizer.ggml.token_type"].contents(), dtype=np.int64)
    tokens = r.fields["tokenizer.ggml.tokens"].contents()
    assert len(ttype) == N_VOCAB, len(ttype)

    seqs = load_sequences(Path(a.tokenizer))
    train = {d: np.zeros(N_VOCAB, np.int64) for d in DOMAINS}
    held = {d: [] for d in DOMAINS}
    n_tok = Counter()
    for dom, key, ids in seqs:
        if _is_heldout(key):
            held[dom].append(ids)
        else:
            np.add.at(train[dom], ids, 1)
        n_tok[dom] += len(ids)

    # balanced score: every domain gets equal weight regardless of its token count
    score = np.zeros(N_VOCAB)
    for d in DOMAINS:
        tot = train[d].sum()
        if tot:
            score += train[d] / tot
    score /= sum(1 for d in DOMAINS if train[d].sum())

    forced = set(np.nonzero(ttype == TOKEN_TYPE_BYTE)[0].tolist())
    forced |= {i for i in range(N_VOCAB) if ttype[i] == TOKEN_TYPE_CONTROL and score[i] > 0}
    forced |= {i for i, t in enumerate(tokens) if len(t) == 1 and 32 <= ord(t) < 127}
    forced |= {0, 1, 2, 3, 105, 106}  # pad/eos/bos/unk, <|turn>, <turn|>

    order_rest = np.lexsort((np.arange(N_VOCAB), -score))  # score desc, id asc
    forced_l = sorted(forced, key=lambda i: (-score[i], i))
    fs = set(forced_l)
    ranking = np.asarray(forced_l + [i for i in order_rest if i not in fs], dtype=np.int64)
    assert len(ranking) == N_VOCAB and len(set(ranking.tolist())) == N_VOCAB

    rank_of = np.empty(N_VOCAB, np.int64)
    rank_of[ranking] = np.arange(N_VOCAB)
    sizes = [16384, 24576, 32768, 49152, 65536]
    cov = {}
    for d in DOMAINS:
        ids = np.concatenate(held[d]) if held[d] else np.zeros(0, np.int64)
        cov[d] = {"heldout_tokens": int(len(ids))}
        for n in sizes:
            cov[d][f"top{n // 1024}k"] = float((rank_of[ids] < n).mean()) if len(ids) else None
    allids = np.concatenate([np.concatenate(v) for v in held.values() if v])
    cov["all"] = {"heldout_tokens": int(len(allids))}
    cov["all"].update({f"top{n // 1024}k": float((rank_of[allids] < n).mean()) for n in sizes})
    cov["macro_avg"] = {f"top{n // 1024}k": float(np.mean([cov[d][f"top{n // 1024}k"] for d in DOMAINS if cov[d]["heldout_tokens"]])) for n in sizes}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, ranking)
    rep = {
        "ranking_file": str(out),
        "n_sequences": len(seqs),
        "tokens_per_domain": dict(n_tok),
        "n_forced": len(forced),
        "heldout_split": "md5(id) % 10 == 0",
        "coverage_heldout": cov,
    }
    Path(str(out).replace(".npy", "_report.json")).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def cmd_prune(a: argparse.Namespace) -> None:
    ranking = np.load(a.ranking).astype(np.int64)
    keep = ranking[: a.keep]
    r = gguf.GGUFReader(a.gguf)
    arch = r.fields["general.architecture"].contents()
    assert arch == "gemma4-assistant", arch

    w = gguf.GGUFWriter(a.out, arch=arch, endianess=r.endianess)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    w.add_uint32(f"{arch}.qloth.vocab_pruned_rows", int(a.keep))
    w.add_string(f"{arch}.qloth.vocab_prune_ranking", Path(a.ranking).name)

    tensors = []
    for t in r.tensors:
        data = t.data
        if t.name == "token_embd.weight":
            assert data.shape[0] == N_VOCAB, data.shape  # (rows, row_bytes) for quantized types
            data = np.ascontiguousarray(data[keep])
        tensors.append((t.name, data, t.tensor_type))
    tensors.append(("masked_embd_ordering", keep.copy(), None))

    for name, data, ttype in tensors:
        if ttype is None:
            w.add_tensor_info(name, data.shape, data.dtype, data.nbytes)
        else:
            w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ttype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, data, _ in tensors:
        w.write_tensor_data(data)
    w.close()

    # verify: every kept row is byte-identical to the source row
    r2 = gguf.GGUFReader(a.out)
    src = next(t for t in r.tensors if t.name == "token_embd.weight").data
    dst = next(t for t in r2.tensors if t.name == "token_embd.weight").data
    ordt = next(t for t in r2.tensors if t.name == "masked_embd_ordering")
    assert np.array_equal(np.asarray(ordt.data), keep)
    assert np.array_equal(np.asarray(dst), np.asarray(src)[keep])
    mib = lambda b: round(b / 2**20, 1)  # noqa: E731
    print(json.dumps({
        "out": a.out, "keep": int(a.keep), "ordering_dtype": ordt.tensor_type.name,
        "token_embd_MiB": [mib(src.nbytes), mib(dst.nbytes)],
        "file_MiB": [mib(os.path.getsize(a.gguf)), mib(os.path.getsize(a.out))],
        "rows_byte_identical": True,
    }))


def cmd_oov(a: argparse.Namespace) -> None:
    ranking = np.load(a.ranking).astype(np.int64)
    rank_of = np.empty(N_VOCAB, np.int64)
    rank_of[ranking] = np.arange(N_VOCAB)
    data = json.loads(Path(a.ids).read_text())
    res = {}
    for name, ids in data.items():
        ids = np.asarray(ids, np.int64)
        res[name] = {"n": int(len(ids))}
        for n in a.sizes:
            res[name][f"oov_top{n // 1024}k"] = float((rank_of[ids] >= n).mean()) if len(ids) else None
    print(json.dumps(res, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rank")
    s.add_argument("--gguf", default=str(ROOT / "models/gemma4-26b/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"))
    s.add_argument("--tokenizer", default=str(ROOT / "tokenizer.json"))
    s.add_argument("--out", default=str(ROOT / "artifacts/research/drafter_vocab/ranking_balanced.npy"))
    s.set_defaults(fn=cmd_rank)
    s = sub.add_parser("prune")
    s.add_argument("--gguf", required=True)
    s.add_argument("--ranking", required=True)
    s.add_argument("--keep", type=int, required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_prune)
    s = sub.add_parser("oov")
    s.add_argument("--ranking", required=True)
    s.add_argument("--ids", required=True)
    s.add_argument("--sizes", type=int, nargs="+", default=[32768, 49152])
    s.set_defaults(fn=cmd_oov)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
