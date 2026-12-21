#!/usr/bin/env python3
"""Offline replay of the qloth adaptive draft-length controller (--spec-draft-adaptive) on the real P3 MTP traces.

Data: artifacts/research/p0_p3_raw/{sweep,ab}.jsonl (Colab L4, llama-speculative-simple, greedy, [QSTEP] n_drafted n_accepted).

Model (validated below against the measured fixed-n runs):
  * Greedy output does not depend on the draft length, so all traces of one (model, drafter, prompt) produce the same
    tokens and can be aligned by generated-token index. A step that starts at token g, drafts n and accepts k says that
    tokens g..g+k-1 were draftable (z=1) and, if k < n, token g+k was not (z=0). Observations of all traces are pooled
    per token (interpretation B of P3: acceptance does not depend on the draft depth); unobserved tokens get the
    prompt's mean acceptance. This keeps the real local structure (bursts of easy/hard tokens) the controller reacts to.
  * Step time T(n) = alpha + beta * n_drafted, least-squares fit on the measured runs of the same (model, drafter).

Policies: fixed n = 1..4, per-domain oracle fixed n, and the adaptive controller exactly as implemented in
common/speculative.cpp (EWMA of accepted / rejected draft positions -> geometric MLE a -> n maximizing
E[tokens | a, n] / (1 + rho * n)).

usage: python3 replay_adaptive_nmax.py [--out artifacts/research/adaptive_nmax_replay.json]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "artifacts/research/p0_p3_raw"
N_TOK = 256
DOMAIN = lambda pid: pid.rstrip("0123456789")  # noqa: E731


def load(name):
    return [json.loads(line) for line in open(RAW / name)]


def z_stream(traces, n_tok=N_TOK, seed=0):
    """pool the step observations of the traces of one prompt into a per-token draftable probability.
    greedy output can differ between draft lengths (verify batch-shape numerics), so every trace only contributes the
    tokens before its first divergence from the reference trace (the one with the longest draft)"""
    ref = max(traces, key=lambda r: (r["n_max"], -r.get("p_min", 0.0)))["tokens"]
    ones, zeros = np.zeros(n_tok + 16), np.zeros(n_tok + 16)
    for tr in traces:
        div = next((i for i, (a, b) in enumerate(zip(tr["tokens"], ref)) if a != b), len(ref))
        g = 0
        for n_d, k in tr["steps"]:
            # the step at g predicts tokens g+1.. (token 0 of the trace is sampled from the prompt)
            if g >= min(n_tok, div - 1):
                break
            hi = min(k, div - 1 - g)
            ones[g:g + hi] += 1
            if k < n_d and k < div - 1 - g:
                zeros[g + k] += 1
            g += k + 1
    obs = ones + zeros
    a_mean = ones.sum() / max(obs.sum(), 1)
    p = np.where(obs > 0, ones / np.maximum(obs, 1), a_mean)[:n_tok]
    rng = random.Random(seed)
    # tokens observed with conflicting outcomes (rare) or never observed are drawn with their probability
    z = [1 if pi >= 1.0 else 0 if pi <= 0.0 else int(rng.random() < pi) for pi in p]
    return z, float(a_mean), float((obs[:n_tok] > 0).mean())


def fit_time(runs):
    """decode_s = alpha * n_steps + beta * sum(n_drafted)"""
    X = np.array([[len(r["steps"]), sum(s[0] for s in r["steps"])] for r in runs], float)
    y = np.array([r["decode_s"] for r in runs])
    (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ np.array([alpha, beta])
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(alpha), float(beta), float(r2)


class Adaptive:
    """mirror of common_speculative_adapt in common/speculative.cpp"""

    def __init__(self, n_max, rho, decay, a0=0.7, w0=2.0):
        self.n_max, self.rho, self.decay, self.a0, self.w0 = n_max, rho, decay, a0, w0
        self.n_acc = self.n_rej = 0.0

    def n_draft(self):
        a = (self.n_acc + self.a0 * self.w0) / (self.n_acc + self.n_rej + self.w0)
        a = min(a, 0.999)
        best, best_v = 1, -1.0
        for n in range(1, self.n_max + 1):
            v = (1 - a ** (n + 1)) / ((1 - a) * (1 + self.rho * n))
            if v > best_v + 1e-12:
                best, best_v = n, v
        return best

    def accept(self, n_drafted, k):
        self.n_acc = self.decay * self.n_acc + k
        self.n_rej = self.decay * self.n_rej + (1 if k < n_drafted else 0)


class Fixed:
    def __init__(self, n):
        self.n = n

    def n_draft(self):
        return self.n

    def accept(self, n_drafted, k):
        pass


class Hysteresis:
    """the threshold rule from the brief: EWMA acceptance > hi -> n_hi, < lo -> n_lo"""

    def __init__(self, lo=0.58, hi=0.72, n_lo=2, n_hi=4, decay=0.8, start=3):
        self.lo, self.hi, self.n_lo, self.n_hi, self.decay, self.n = lo, hi, n_lo, n_hi, decay, start
        self.n_acc = self.n_rej = 0.0

    def n_draft(self):
        return self.n

    def accept(self, n_drafted, k):
        self.n_acc = self.decay * self.n_acc + k
        self.n_rej = self.decay * self.n_rej + (1 if k < n_drafted else 0)
        a = (self.n_acc + 1.4) / (self.n_acc + self.n_rej + 2)
        if a > self.hi:
            self.n = self.n_hi
        elif a < self.lo:
            self.n = self.n_lo


def simulate(z, policy, alpha, beta, n_tok=N_TOK):
    g, t, steps, drafted = 0, 0.0, 0, 0
    while g < n_tok:
        n = policy.n_draft()
        k = 0
        while k < n and g + k < len(z) and z[g + k]:
            k += 1
        policy.accept(n, k)
        t += alpha + beta * n
        g += k + 1
        steps += 1
        drafted += n
    return n_tok / t, n_tok / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts/research/adaptive_nmax_replay.json"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    sweep, ab = load("sweep.jsonl"), load("ab.jsonl")
    out = {"model": "see docstring", "groups": {}}

    groups = {
        # (label, runs used for the token streams, runs used for the time fit, measured fixed-n reference runs)
        "UD-IQ2_M/full262k (sweep, n_max 1-4)": (
            [r for r in sweep if r["p_min"] == 0.0], None, [r for r in sweep if r["p_min"] == 0.0]),
        "UD-IQ2_M/vp48k (ab, n_max 3)": (
            [r for r in ab if r["model"] == "UD-IQ2_M" and r["drafter"] == "vp48k"],
            [r for r in ab if r["model"] == "UD-IQ2_M" and r["drafter"] == "vp48k"], []),
        "IQ2_M/vp48k (ab, n_max 3)": (
            [r for r in ab if r["model"] == "IQ2_M" and r["drafter"] == "vp48k"],
            [r for r in ab if r["model"] == "IQ2_M" and r["drafter"] == "vp48k"], []),
    }

    sweep0 = [r for r in sweep if r["p_min"] == 0.0]  # the p_min > 0 runs stop drafts early and cost differently
    alpha_full, beta_full, r2_full = fit_time(sweep0)
    for label, (stream_runs, time_runs, ref_runs) in groups.items():
        if "sweep" in label:
            alpha, beta, r2 = alpha_full, beta_full, r2_full
        else:
            # all ab runs draft n=3, so beta is not identifiable alone: keep alpha of the full-drafter fit of the same
            # target (verify cost does not depend on the drafter) and solve beta per run
            same_tgt_full = [r for r in ab if r["model"] == stream_runs[0]["model"] and r["drafter"] == "full262k"]
            a_f = alpha_full if stream_runs[0]["model"] == "UD-IQ2_M" else None
            if a_f is None:  # TF target: scale UD alpha by the measured MTP-off speed ratio (74.5 vs 82.7 tok/s)
                a_f = alpha_full * 82.7 / 74.5
            alpha = a_f
            betas = [(r["decode_s"] - alpha * len(r["steps"])) / sum(s[0] for s in r["steps"]) for r in time_runs]
            beta, r2 = float(np.median(betas)), None
            del same_tgt_full
        rho = beta / alpha
        by_prompt = defaultdict(list)
        for r in stream_runs:
            by_prompt[r["prompt"]].append(r)

        g = {"alpha_ms": alpha * 1e3, "beta_ms": beta * 1e3, "rho": rho, "time_fit_r2": r2, "prompts": {}}
        # validation: simulated vs measured tok/s of the fixed-n reference runs
        if ref_runs:
            val = []
            for r in ref_runs:
                z, _, _ = z_stream(by_prompt[r["prompt"]])
                sim, _ = simulate(z, Fixed(r["n_max"]), alpha, beta)
                val.append((r["prompt"], r["n_max"], r["tok_s"], sim))
            err = [abs(s - m) / m for _, _, m, s in val]
            g["validation_fixed_n"] = {"mean_abs_rel_err": float(np.mean(err)), "max_abs_rel_err": float(np.max(err)),
                                       "rows": [dict(prompt=p, n=n, measured=m, simulated=s) for p, n, m, s in val]}

        policies = {f"fixed{n}": (lambda n=n: Fixed(n)) for n in (1, 2, 3, 4)}
        for decay in (0.5, 0.7, 0.8, 0.9):
            policies[f"adaptive(rho={rho:.3f},decay={decay})"] = (lambda d=decay: Adaptive(4, rho, d))
        policies["adaptive(rho=0.25,decay=0.7)"] = lambda: Adaptive(4, 0.25, 0.7)
        policies["DEFAULT adaptive(rho=0.25,decay=0.9)"] = lambda: Adaptive(4, 0.25, 0.9)  # the C++ defaults
        policies["hysteresis(0.58/0.72 -> 2/4)"] = lambda: Hysteresis()
        # extrapolation beyond the measured draft depth (P3 measured n_max <= 4; per-depth acceptance was flat)
        policies["EXTRAP fixed6"] = lambda: Fixed(6)
        policies[f"EXTRAP adaptive n_max=6 (rho={rho:.3f},decay=0.8)"] = lambda: Adaptive(6, rho, 0.8)

        res = defaultdict(dict)
        for pid, runs in sorted(by_prompt.items()):
            cov = None
            for name, mk in policies.items():
                vals = []
                for seed in range(args.seeds):
                    z, a_mean, cov = z_stream(runs, seed=seed)
                    vals.append(simulate(z, mk(), alpha, beta))
                res[pid][name] = float(np.mean([v[0] for v in vals]))
            res[pid]["_accept_mean"] = a_mean
            res[pid]["_token_coverage"] = cov
        g["prompts"] = res

        # aggregate per policy (mean over prompts) + per-domain oracle fixed n
        names = list(policies)
        agg = {n: float(np.mean([res[p][n] for p in res])) for n in names}
        dom = defaultdict(list)
        for p in res:
            dom[DOMAIN(p)].append(p)
        oracle_n = {d: max((1, 2, 3, 4), key=lambda n: np.mean([res[p][f"fixed{n}"] for p in ps])) for d, ps in dom.items()}
        agg["oracle_per_domain_fixed(1-4)"] = float(np.mean([res[p][f"fixed{oracle_n[DOMAIN(p)]}"] for p in res]))
        g["oracle_n_per_domain"] = oracle_n
        g["aggregate_tok_s"] = agg
        base = agg["fixed3"]
        g["gain_vs_fixed3_pct"] = {k: 100 * (v / base - 1) for k, v in agg.items()}
        g["per_domain_tok_s"] = {d: {n: float(np.mean([res[p][n] for p in ps])) for n in names} for d, ps in dom.items()}
        out["groups"][label] = g

    Path(args.out).write_text(json.dumps(out, indent=1))
    for label, g in out["groups"].items():
        print(f"\n== {label}: alpha={g['alpha_ms']:.2f} ms, beta={g['beta_ms']:.2f} ms/draft, rho={g['rho']:.3f}, "
              f"fit R2={g['time_fit_r2']}")
        if "validation_fixed_n" in g:
            v = g["validation_fixed_n"]
            print(f"   replay vs measured fixed-n tok/s: mean |err| {100*v['mean_abs_rel_err']:.1f}%, max {100*v['max_abs_rel_err']:.1f}%")
        print("   oracle n per domain:", g["oracle_n_per_domain"])
        for d, row in g["per_domain_tok_s"].items():
            best_fixed = max(row[f"fixed{n}"] for n in (1, 2, 3, 4))
            ad = "DEFAULT adaptive(rho=0.25,decay=0.9)"
            print(f"   {d:5s} fixed1-4: " + " ".join(f"{row[f'fixed{n}']:6.1f}" for n in (1, 2, 3, 4)) +
                  f" | {ad}: {row[ad]:6.1f} ({100*(row[ad]/row['fixed3']-1):+.1f}% vs n3, {100*(row[ad]/best_fixed-1):+.1f}% vs best fixed)")
        for k, v in g["gain_vs_fixed3_pct"].items():
            print(f"   {k:40s} {g['aggregate_tok_s'][k]:7.2f} tok/s  {v:+5.1f}% vs fixed3")


if __name__ == "__main__":
    main()
