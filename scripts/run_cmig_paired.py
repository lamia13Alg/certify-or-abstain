"""Same-patient comparison (standard CRC vs our rule on exactly the patients our rule accepts), ablation of the
target term p_{n+1} (set to 0, as in run_decompose.py), influence of removing one target patient from the weight
fit, physical-centre bootstrap of the mean joint-FNR margin (cardiac phases kept together) and detectable excess.

    python scripts/run_cmig_paired.py --prostate data/prostate_summaries/strong --mnms runs_mnms --out results/cmig
"""
import argparse, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights, twosided  # noqa: E402
from run_revision import certify  # noqa: E402
from run_cmig_review import SETS  # noqa: E402


def load(root, s, ph):
    z = np.load(os.path.join(root, s, "summaries.npz")); D = {k: z[k] for k in z.files}
    role = D["role"].copy()
    if ph != "all":
        role[D["phase"] != ph] = "excluded"
    cal, tst = np.where(role == "cal")[0], np.where(role == "test")[0]
    ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
    F, FD = losses.fnr_curve(ha, hp, D["n_pos"]), losses.fdr_curve(ha, hp)
    V = losses.volume_curve(ha, D["voxel_volume_ml"])
    n = list(D["unc_names"]); x = np.log(D["unc"][:, n.index("entropy_pred")] + 1e-6)
    hists[(tag_of[root, s, ph])] = (ha, hp, D["n_pos"])
    return F, FD, V, D["vol_true_ml"], x, cal, tst


hists, tag_of = {}, {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prostate", default="data/prostate_summaries/strong")
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--out", default="results/cmig")
    a = ap.parse_args()
    roots = {"PROSTATE": a.prostate, "MNMS": a.mnms}
    rng = np.random.default_rng(0)
    prng = np.random.default_rng(1)
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            tag_of[roots[root], s, ph] = (tag, s)
    rows, infl, ab, mg, mgs = [], [], [], {}, {}
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            F, FD, V, vt, x, cal, tst = load(roots[root], s, ph)
            wc, wt = weights.loo_weights(x[cal], x[tst], C=1.0)
            io, co = certify(F, FD, cal, tst, wc, wt, af, ad)
            isd, cs = certify(F, FD, cal, tst, np.ones(len(cal)), np.ones(len(tst)), af, ad)
            A = co.astype(bool)
            rv = lambda idx: np.abs(V[tst, idx] - vt[tst]) / vt[tst]  # noqa: E731
            r = dict(tag=tag, site=s, n_test=len(tst), n_acc=int(A.sum()),
                     ess_rel=(wc.sum() ** 2 / (wc ** 2).sum()) / len(cal))
            if A.any():
                r.update(std_fnr_on_acc=F[tst, isd][A].mean(), ours_fnr_on_acc=F[tst, io][A].mean(),
                         std_fdr_on_acc=FD[tst, isd][A].mean(), ours_fdr_on_acc=FD[tst, io][A].mean(),
                         std_rve_on_acc=np.median(rv(isd)[A]), ours_rve_on_acc=np.median(rv(io)[A]))
            if (~A).any():
                r.update(std_fnr_on_ref=F[tst, isd][~A].mean(), std_fdr_on_ref=FD[tst, isd][~A].mean())
            if A.any():  # paired differences on the accepted patients, thresholds held fixed (Table 7)
                DC = losses.dice_curve(*hists[(tag, s)])
                dfn, dfd = F[tst, io][A] - F[tst, isd][A], FD[tst, io][A] - FD[tst, isd][A]
                bs = np.array([(dfn[b].mean(), dfd[b].mean()) for b in
                               (prng.integers(0, A.sum(), A.sum()) for _ in range(2000))])
                q = np.quantile(bs, [0.025, 0.975], axis=0)
                r.update(dfn=dfn.mean(), dfn_lo=q[0, 0], dfn_hi=q[1, 0], dfd=dfd.mean(), dfd_lo=q[0, 1], dfd_hi=q[1, 1],
                         dice_std=DC[tst, isd][A].mean(), dice_ours=DC[tst, io][A].mean())
            fn, fns = F[tst, io] * co, F[tst, isd] * cs
            r["detectable_excess_80pc"] = (1.645 + 0.842) * fns.std(ddof=1) / np.sqrt(len(tst))
            rows.append(r)
            mg[(tag, s)], mgs[(tag, s)] = af - fn.mean(), af - fns.mean()
            ch = []
            for j in range(len(tst)):
                keep = np.r_[0:j, j + 1:len(tst)]
                a1, a2 = weights.loo_weights(x[cal], x[tst[keep]], C=1.0)
                ch.append(np.mean(certify(F, FD, cal, tst[keep], a1, a2, af, ad)[1] != co[keep]))
            infl.append(dict(tag=tag, site=s, mean_changed=np.mean(ch), max_changed=np.max(ch),
                             any_change_frac=np.mean(np.array(ch) > 0)))
            q = dict(tag=tag, site=s)
            for B, lab in ((1.0, ""), (0.0, "_noP")):
                li, ce = [], []
                for j in range(len(tst)):
                    l, c = twosided.certify_or_abstain(F[cal], FD[cal], wc, wt[j], af, ad, B=B)
                    li.append(int(np.atleast_1d(l)[0])); ce.append(bool(np.atleast_1d(c)[0]))
                li, ce = np.clip(np.array(li), 0, None), np.array(ce)
                q["cert" + lab] = ce.mean()
                q["fnr" + lab] = np.where(ce, F[tst, li], 0).mean()
                q["fdr" + lab] = np.where(ce, FD[tst, li], 0).mean()
            ab.append(q)
    clusters = [[("P", s)] for s in ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]] + \
               [[("ED", c), ("ES", c)] for c in ["C1", "C2", "C3", "C4", "C5"]]
    boot = []
    for m in (mg, mgs):
        st = [np.mean([m[k] for i in rng.integers(0, 11, 11) for k in clusters[i]]) for _ in range(10000)]
        boot.append((np.mean(list(m.values())), *np.quantile(st, [0.025, 0.975])))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "paired_same_patients.csv"), index=False)
    pd.DataFrame(infl).to_csv(os.path.join(a.out, "influence_drop_one.csv"), index=False)
    pd.DataFrame(ab).to_csv(os.path.join(a.out, "pn1_ablation.csv"), index=False)
    pd.DataFrame(boot, columns=["mean_margin", "lo95", "hi95"], index=["ours", "standard"]).to_csv(
        os.path.join(a.out, "centre_bootstrap.csv"))
    print(pd.DataFrame(boot, columns=["mean_margin", "lo95", "hi95"], index=["ours", "standard"]))


if __name__ == "__main__":
    main()
