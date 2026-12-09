"""Analyses added for the CMIG revision (CPU only, from summaries.npz).

--what scores : uncertainty-score ablation (each 1-D score in turn), standard CRC vs score-weighted rule
--what es     : end-systole at the end-diastole targets (0.15, 0.25)
--what env    : FDR running-max envelope vs raw (non-monotone) FDR in the upper threshold
--what time   : wall-clock time of the calibration step per target patient

    python scripts/run_cmig_review.py --what scores --prostate data/prostate_summaries/strong --mnms runs_mnms --out results/cmig
"""
import argparse
import zlib, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, twosided, weights  # noqa: E402
from scrc.crc import weighted_crc_index  # noqa: E402
from run_revision import certify, metrics  # noqa: E402

SCORES = {"entropy_pred": lambda u, n: np.log(u[:, n.index("entropy_pred")] + 1e-6),
          "entropy_soft": lambda u, n: np.log(u[:, n.index("entropy_soft")] + 1e-6),
          "std_pred": lambda u, n: np.log(u[:, n.index("std_pred")] + 1e-6),
          "vol_cv": lambda u, n: np.log(u[:, n.index("vol_cv")] + 1e-6),
          "boundary_ratio": lambda u, n: np.log(u[:, n.index("boundary_ratio")] + 1e-6),
          "one_minus_max_prob": lambda u, n: np.log(1 - u[:, n.index("max_prob")] + 1e-6)}
SETS = [("P", "PROSTATE", ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"], "all", .15, .25),
        ("ED", "MNMS", ["C1", "C2", "C3", "C4", "C5"], "ED", .15, .25),
        ("ES", "MNMS", ["C1", "C2", "C3", "C4", "C5"], "ES", .25, .35)]


def load(root, site, phase, score="entropy_pred"):
    z = np.load(os.path.join(root, site, "summaries.npz"))
    D = {k: z[k] for k in z.files}
    role = D["role"].copy()
    if phase != "all":
        role[D["phase"] != phase] = "excluded"
    ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
    n = list(D["unc_names"])
    return dict(cal=np.where(role == "cal")[0], tst=np.where(role == "test")[0],
                F=losses.fnr_curve(ha, hp, D["n_pos"]), FD=losses.fdr_curve(ha, hp),
                x=SCORES[score](D["unc"], n)[:, None])


def run_pair(S, af, ad, wfun):
    F, FD, x, cal, tst = S["F"], S["FD"], S["x"], S["cal"], S["tst"]
    one_c, one_t = np.ones(len(cal)), np.ones(len(tst))
    std = metrics(F, FD, tst, *certify(F, FD, cal, tst, one_c, one_t, af, ad))
    wc, wt = wfun(x[cal, 0], x[tst, 0])
    ours = metrics(F, FD, tst, *certify(F, FD, cal, tst, wc, wt, af, ad))
    return std, ours


def boot_rows(tag, site, S, af, ad, B, rng, extra):
    wf = lambda a, b: weights.loo_weights(a, b, C=1.0)
    p_std, p_ours = run_pair(S, af, ad, wf)
    bs = {"standard": [], "ours": []}
    for _ in range(B):
        Sb = dict(S); Sb["cal"] = rng.choice(S["cal"], len(S["cal"])); Sb["tst"] = rng.choice(S["tst"], len(S["tst"]))
        g = np.r_[Sb["cal"], Sb["tst"]]  # copy-aware: each leave-one-out fit drops every copy of a patient
        s, o = run_pair(Sb, af, ad, lambda a, b, g=g: weights.loo_weights(a, b, C=1.0, groups=g))
        bs["standard"].append(s); bs["ours"].append(o)
    out = []
    for meth, pt in (("standard", p_std), ("ours", p_ours)):
        b = pd.DataFrame(bs[meth])
        r = {"tag": tag, "site": site, "method": meth, "n_test": len(S["tst"]), "a_fnr": af, "a_fdr": ad, **extra, **pt}
        for c in ("fnr", "fdr"):
            r[c + "_lo95"] = b[c].quantile(0.025); r[c + "_ub95"] = b[c].quantile(0.95)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--what", required=True, choices=["scores", "es", "env", "time"])
    ap.add_argument("--prostate", default="data/prostate_summaries/strong")
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--out", default="results/cmig")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    roots = {"PROSTATE": a.prostate, "MNMS": a.mnms}
    rng = np.random.default_rng(0)
    rows = []
    if a.what == "scores":
        for sc in SCORES:
            for tag, root, sites, ph, af, ad in SETS:
                for s in sites:
                    rows += boot_rows(tag, s, load(roots[root], s, ph, sc), af, ad, a.B,
                                      np.random.default_rng(zlib.crc32(f"{tag}{s}".encode())), {"score": sc})  # same resamples for every score
            print("done", sc, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "scores.csv"), index=False)
    elif a.what == "es":
        for s in SETS[2][2]:
            rows += boot_rows("ES", s, load(roots["MNMS"], s, "ES"), .15, .25, a.B, rng, {})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "es_same_targets.csv"), index=False)
    elif a.what == "env":
        for tag, root, sites, ph, af, ad in SETS:
            for s in sites:
                S = load(roots[root], s, ph)
                F, FD, x, cal, tst = S["F"], S["FD"], S["x"], S["cal"], S["tst"]
                wc, wt = weights.loo_weights(x[cal, 0], x[tst, 0], C=1.0)
                lo = np.asarray(weighted_crc_index(F[cal], wc, wt, af))
                env = twosided.fdr_envelope(FD[cal])
                hi_env = twosided.weighted_crc_upper_index(env, wc, wt, ad)
                # raw FDR: largest index whose weighted-adjusted RAW FDR <= target (no monotonicity, no guarantee)
                num = (wc @ FD[cal])[None, :]; den = (wc.sum() + wt)[:, None]
                adj = num / den + (wt / (wc.sum() + wt))[:, None]
                ok = adj <= ad
                hi_raw = np.where(ok.any(1), FD.shape[1] - 1 - np.argmax(ok[:, ::-1], 1), -1)
                c_env, c_raw = lo <= hi_env, lo <= hi_raw
                idx = np.clip(lo, 0, F.shape[1] - 1)
                rows.append({"tag": tag, "site": s, "n_test": len(tst), "cert_env": c_env.mean(), "cert_raw": c_raw.mean(),
                             "fdr_c_raw_extra": float(FD[tst, idx][c_raw & ~c_env].mean()) if (c_raw & ~c_env).any() else np.nan,
                             "fnr_c_raw_extra": float(F[tst, idx][c_raw & ~c_env].mean()) if (c_raw & ~c_env).any() else np.nan})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "fdr_envelope.csv"), index=False)
    else:
        for tag, root, sites, ph, af, ad in SETS:
            for s in sites:
                S = load(roots[root], s, ph)
                t0 = time.perf_counter()
                for _ in range(20):
                    run_pair(S, af, ad, lambda u, v: weights.loo_weights(u, v, C=1.0))
                dt = (time.perf_counter() - t0) / 20
                rows.append({"tag": tag, "site": s, "n_cal": len(S["cal"]), "n_test": len(S["tst"]),
                             "seconds_per_centre": dt, "ms_per_patient": 1000 * dt / len(S["tst"])})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "timing.csv"), index=False)


if __name__ == "__main__":
    main()
