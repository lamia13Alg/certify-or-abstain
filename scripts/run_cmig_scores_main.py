"""Table 6 on the resamples of the main bootstrap: our rule with each of six uncertainty scores, evaluated on
exactly the bootstrap resamples of run_revision.py (same seed, same order of random draws), with copy-aware
leave-one-out weight fits. The row for the main score reproduces rev_<tag>.csv of run_revision.py --copy_aware.

    python scripts/run_cmig_scores_main.py --runs "data/prostate_summaries/strong/*" --tag P --out results/cmig/boot_copy
    python scripts/run_cmig_scores_main.py --runs "runs_mnms/*" --phase ED --tag ED --out results/cmig/boot_copy
    python scripts/run_cmig_scores_main.py --runs "runs_mnms/*" --phase ES --alpha_fnr 0.25 --alpha_fdr 0.35 --tag ES ...
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import one_run, certify, metrics  # noqa: E402
from run_cmig_review import SCORES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--phase", default="all")
    ap.add_argument("--alpha_fnr", type=float, default=0.15)
    ap.add_argument("--alpha_fdr", type=float, default=0.25)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/cmig/boot_copy")
    a = ap.parse_args()
    rng = np.random.default_rng(0)            # as in run_revision.py
    qs = [0.80, 0.90, 0.95]
    rows = []
    for p in sorted({q for pat in a.runs for q in glob.glob(pat)}):
        f = os.path.join(p, "summaries.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f); D = {k: z[k] for k in z.files}
        role = D["role"].copy()
        if a.phase != "all" and "phase" in D:
            role[D["phase"] != a.phase] = "excluded"
        val, cal, tst = (np.where(role == r)[0] for r in ("val", "cal", "test"))
        ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
        F, FD = losses.fnr_curve(ha, hp, D["n_pos"]), losses.fdr_curve(ha, hp)
        names = list(D["unc_names"]); site = str(D["target_site"])
        X = {s: SCORES[s](D["unc"], names) for s in SCORES}
        x_main = np.log(D["unc"][:, names.index("entropy_pred")] + 1e-6)[:, None]

        def ours(x, c, t, groups=None):
            wc, wt = weights.loo_weights(x[c], x[t], C=1.0, groups=groups)
            return metrics(F, FD, t, *certify(F, FD, c, t, wc, wt, a.alpha_fnr, a.alpha_fdr))
        point = {s: ours(X[s], cal, tst) for s in SCORES}
        boot = {s: [] for s in SCORES}
        for _ in range(a.B):
            cb, tb, vb = rng.choice(cal, len(cal)), rng.choice(tst, len(tst)), rng.choice(val, len(val))
            one_run(F, FD, x_main, vb, cb, tb, a.alpha_fnr, a.alpha_fdr, 1.0, rng, qs, copy_aware=True)  # keeps the draws in step
            for s in SCORES:
                boot[s].append(ours(X[s], cb, tb, groups=np.r_[cb, tb]))
        for s in SCORES:
            b = pd.DataFrame(boot[s])
            r = {"tag": a.tag, "site": site, "score": s, "n_test": len(tst), "a_fnr": a.alpha_fnr, "a_fdr": a.alpha_fdr, **point[s]}
            for c in ("fnr", "fdr"):
                r[c + "_lo95"] = b[c].quantile(0.025); r[c + "_ub95"] = b[c].quantile(0.95)
            rows.append(r)
        print("done", a.tag, site, flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"scores_main_{a.tag}.csv"), index=False)


if __name__ == "__main__":
    main()
