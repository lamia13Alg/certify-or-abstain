"""Controlled perturbations of the prostate target images (CMIG revision, Table 8 and Table S14).

Input: the folder written by notebooks/kaggle_cmig_perturb_fig.ipynb (cmig_gpu_prostate/<centre>/summ_<cond>.npz,
target patients only) and the original summaries (calibration and validation patients unchanged).

    python scripts/run_cmig_perturb.py --gpu cmig_gpu_prostate --orig data/prostate_summaries/strong --out results/cmig/perturb
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify, metrics, gate, one_run  # noqa: E402

SITES = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]
AF, AD = 0.15, 0.25


def combined(orig, gpu, site, cond):
    o = np.load(f"{orig}/{site}/summaries.npz"); n = np.load(f"{gpu}/{site}/summ_{cond}.npz")
    keep = np.where(o["role"] != "test")[0]
    ha = np.concatenate([o["hist_all"][keep, 0], n["hist_all"][:, 0]])
    hp = np.concatenate([o["hist_pos"][keep, 0], n["hist_pos"][:, 0]])
    npos = np.concatenate([o["n_pos"][keep], n["n_pos"]]); role = np.concatenate([o["role"][keep], n["role"]])
    u = np.concatenate([o["unc"][keep, list(o["unc_names"]).index("entropy_pred")],
                        n["unc"][:, list(n["unc_names"]).index("entropy_pred")]])
    val, cal, tst = (np.where(role == r)[0] for r in ("val", "cal", "test"))
    return dict(F=losses.fnr_curve(ha, hp, npos), FD=losses.fdr_curve(ha, hp), DC=losses.dice_curve(ha, hp, npos),
                x=np.log(u + 1e-6)[:, None], val=val, cal=cal, tst=tst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--orig", default="data/prostate_summaries/strong")
    ap.add_argument("--out", default="results/cmig/perturb")
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    conds = ["clean"] + [os.path.basename(f)[5:-4] for f in sorted(glob.glob(f"{a.gpu}/BIDMC/summ_*.npz")) if "clean" not in f]
    D = {(s, c): combined(a.orig, a.gpu, s, c) for s in SITES for c in conds}
    rows, ess_rows, boot = [], [], []
    for c in conds:
        for s in SITES:
            d = D[(s, c)]; F, FD, x, cal, tst = d["F"], d["FD"], d["x"], d["cal"], d["tst"]
            r = one_run(F, FD, x, d["val"], cal, tst, AF, AD, 1.0, np.random.default_rng(1), [0.8, 0.9, 0.95])
            m = F.shape[1] // 2
            for meth, v in r.items():
                if meth != "delta":
                    rows.append(dict(cond=c, site=s, method=meth, n=len(tst), dice05=float(d["DC"][tst, m].mean()), **v))
            wc, wt = weights.loo_weights(x[cal, 0], x[tst, 0], C=1.0); ess = wc.sum() ** 2 / (wc ** 2).sum()
            idx, cert = certify(F, FD, cal, tst, wc, wt, AF, AD)
            if ess < 10:
                cert = np.zeros_like(cert)
            ess_rows.append(dict(cond=c, site=s, n=len(tst), ess=ess, **metrics(F, FD, tst, idx, cert)))
            rng = np.random.default_rng(0); bs = {"standard": [], "ours": []}
            for _ in range(a.B):
                cb, tb = rng.choice(cal, len(cal)), rng.choice(tst, len(tst))
                bs["standard"].append(metrics(F, FD, tb, *certify(F, FD, cb, tb, np.ones(len(cb)), np.ones(len(tb)), AF, AD)))
                wcb, wtb = weights.loo_weights(x[cb, 0], x[tb, 0], C=1.0, groups=np.r_[cb, tb])
                bs["ours"].append(metrics(F, FD, tb, *certify(F, FD, cb, tb, wcb, wtb, AF, AD)))
            for meth, v in bs.items():
                v = pd.DataFrame(v)
                boot.append(dict(cond=c, site=s, method=meth, fnr_lo=v.fnr.quantile(.025), fdr_lo=v.fdr.quantile(.025)))
    P = pd.DataFrame(rows); P["above"] = (P.fnr > AF + 1e-12) | (P.fdr > AD + 1e-12)
    E = pd.DataFrame(ess_rows); E["above"] = (E.fnr > AF + 1e-12) | (E.fdr > AD + 1e-12)
    Bt = pd.DataFrame(boot); Bt["sig"] = (Bt.fnr_lo > AF) | (Bt.fdr_lo > AD)
    qgrid = np.round(np.arange(0.05, 1.0001, 0.0025), 4)

    def gate_pooled(c, q):
        g = []
        for s in SITES:
            d = D[(s, c)]; mm = metrics(d["F"], d["FD"], d["tst"], *gate(d["F"], d["FD"], d["x"], d["cal"], d["tst"], AF, AD, q))
            mm.update(n=len(d["tst"])); g.append(mm)
        g = pd.DataFrame(g); return g, np.average(g.cert, weights=g.n)
    summ = []
    for rule, tab in (("ours", P[P.method == "ours"]), ("ours_ess", E)):
        for c in conds:
            t = tab[tab.cond == c]; w = t.n; tgt = np.average(t.cert, weights=w)
            q = min(qgrid, key=lambda q: (abs(gate_pooled(c, q)[1] - tgt), -q)); g, _ = gate_pooled(c, q)
            st = P[(P.cond == c) & (P.method == "standard")]
            acc = lambda df: np.sum(df.fnr * df.n) / np.sum(df.cert * df.n) if np.sum(df.cert * df.n) > 0 else np.nan  # noqa: E731
            summ.append(dict(rule=rule, cond=c, dice05=np.average(st.dice05, weights=st.n), std_fdr=np.average(st.fdr, weights=st.n),
                             std_sig=int(Bt[(Bt.cond == c) & (Bt.method == "standard")].sig.sum()), std_above=int(st.above.sum()),
                             cert=tgt, sig=int(Bt[(Bt.cond == c) & (Bt.method == "ours")].sig.sum()) if rule == "ours" else np.nan,
                             above=int(t.above.sum()), fnr_acc=acc(t), gate_q=q, gate_above=int(((g.fnr > AF + 1e-12) | (g.fdr > AD + 1e-12)).sum()),
                             gate_fnr_acc=acc(g)))
    os.makedirs(a.out, exist_ok=True)
    P.to_csv(f"{a.out}/points.csv", index=False); E.to_csv(f"{a.out}/ess_rule.csv", index=False)
    Bt.to_csv(f"{a.out}/bootstrap.csv", index=False); pd.DataFrame(summ).to_csv(f"{a.out}/summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == "__main__":
    main()
