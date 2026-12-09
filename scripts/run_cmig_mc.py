"""Number of Monte Carlo samples and boundary distance (CMIG revision), prostate.

Input: the folder written by notebooks/kaggle_cmig_mc_hd95.ipynb:
    <gpu>/<centre>/summ_mc<K>.npz   summaries of every calibration, validation and target patient, K in {4, 8, 16, 32}
    <gpu>/<centre>/probs/<case>.npz mean probability map (K = 8) of every target patient, with label, roi and spacing
Outputs (--out):
    mc_scores.csv     per centre and K: rank correlation of log U with K = 32, decisions changed against K = 8
    mc_rules.csv      per centre and K: standard CRC and our rule, point estimates and bootstrap bounds
    mc_summary.csv    per K: significant violations, estimates above target, coverage (pooled, macro)
    hd95.csv          per target patient: HD95 (mm) of the standard-CRC and of our mask at their thresholds (K = 8)

    python scripts/run_cmig_mc.py --gpu cmig_gpu_mc_prostate --out results/cmig/mc
"""
import argparse, glob, os, sys, zlib
import numpy as np, pandas as pd
from scipy import ndimage, stats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify, metrics  # noqa: E402

SITES = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]
AF, AD = 0.15, 0.25
KS = [4, 8, 16, 32]


def load(path):
    z = np.load(path); n = list(z["unc_names"])
    u = z["unc"][:, n.index("entropy_pred")]
    role = z["role"]
    return dict(F=losses.fnr_curve(z["hist_all"][:, 0], z["hist_pos"][:, 0], z["n_pos"]), FD=losses.fdr_curve(z["hist_all"][:, 0], z["hist_pos"][:, 0]),
                x=np.log(u + 1e-6)[:, None], cal=np.where(role == "cal")[0], tst=np.where(role == "test")[0], name=z["name"].astype(str))


def decide(S, cal=None, tst=None, groups=False):
    cal = S["cal"] if cal is None else cal; tst = S["tst"] if tst is None else tst
    F, FD, x = S["F"], S["FD"], S["x"]
    std = certify(F, FD, cal, tst, np.ones(len(cal)), np.ones(len(tst)), AF, AD)
    wc, wt = weights.loo_weights(x[cal, 0], x[tst, 0], C=1.0, groups=np.r_[cal, tst] if groups else None)
    return std, certify(F, FD, cal, tst, wc, wt, AF, AD)


def hd95(a, b, spacing):
    """Symmetric 95th-percentile surface distance (mm) between two binary masks; NaN if either is empty."""
    if not a.any() or not b.any():
        return np.nan
    sa = a ^ ndimage.binary_erosion(a); sb = b ^ ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.r_[da, db], 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", default="results/cmig/mc")
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = {(s, k): load(f"{a.gpu}/{s}/summ_mc{k}.npz") for s in SITES for k in KS}
    sc, rules, hd = [], [], []
    for s in SITES:
        ref32, ref8 = D[(s, 32)], D[(s, 8)]
        d8 = decide(ref8)
        for k in KS:
            S = D[(s, k)]
            assert (S["name"] == ref8["name"]).all()
            dk = decide(S)
            rho = stats.spearmanr(S["x"][:, 0], ref32["x"][:, 0]).correlation
            sc.append(dict(site=s, K=k, spearman_logU_vs_K32=rho, ours_changed_vs_K8=float((dk[1][1] != d8[1][1]).mean())))
            rng = np.random.default_rng(zlib.crc32(f"mc{s}".encode()))  # same resamples for every K
            bs = {"standard": [], "ours": []}
            for _ in range(a.B):
                cb, tb = rng.choice(S["cal"], len(S["cal"])), rng.choice(S["tst"], len(S["tst"]))
                st, ou = decide(S, cb, tb, groups=True)
                bs["standard"].append(metrics(S["F"], S["FD"], tb, *st)); bs["ours"].append(metrics(S["F"], S["FD"], tb, *ou))
            for meth, (idx, cert) in (("standard", dk[0]), ("ours", dk[1])):
                b = pd.DataFrame(bs[meth])
                rules.append(dict(site=s, K=k, method=meth, n=len(S["tst"]), **metrics(S["F"], S["FD"], S["tst"], idx, cert),
                                  fnr_lo=b.fnr.quantile(.025), fdr_lo=b.fdr.quantile(.025), fnr_ub=b.fnr.quantile(.95), fdr_ub=b.fdr.quantile(.95)))
        # HD95 at the K = 8 thresholds
        nb = ref8["F"].shape[1] - 1
        (i_std, c_std), (i_our, c_our) = d8
        for j, t in enumerate(ref8["tst"]):
            f = f"{a.gpu}/{s}/probs/{ref8['name'][t]}.npz"
            if not os.path.exists(f):
                continue
            z = np.load(f); mean = z["mean"].astype(np.float32); lab = z["label"] > 0; roi = z["roi"] > 0; sp = z["spacing"].astype(float)
            m_std = (mean >= 1 - i_std[j] / nb) & roi; m_our = (mean >= 1 - i_our[j] / nb) & roi
            hd.append(dict(site=s, case=ref8["name"][t], certified=bool(c_our[j]), hd95_standard=hd95(m_std, lab, sp),
                           hd95_ours=hd95(m_our, lab, sp) if c_our[j] else np.nan, hd95_net05=hd95((mean >= 0.5) & roi, lab, sp)))
        print("done", s, flush=True)
    R = pd.DataFrame(rules)
    R["sig"] = (R.fnr_lo > AF) | (R.fdr_lo > AD); R["above"] = (R.fnr > AF + 1e-12) | (R.fdr > AD + 1e-12)
    R["ub_ok"] = (R.fnr_ub <= AF) & (R.fdr_ub <= AD)
    summ = R.groupby(["K", "method"]).apply(lambda g: pd.Series(dict(
        sig=int(g.sig.sum()), above=int(g.above.sum()), ub_ok=int(g.ub_ok.sum()),
        cert_pooled=np.average(g.cert, weights=g.n), cert_macro=g.cert.mean(),
        centres_all_referred=int((g.cert == 0).sum())))).reset_index()
    pd.DataFrame(sc).to_csv(f"{a.out}/mc_scores.csv", index=False); R.to_csv(f"{a.out}/mc_rules.csv", index=False)
    summ.to_csv(f"{a.out}/mc_summary.csv", index=False); pd.DataFrame(hd).to_csv(f"{a.out}/hd95.csv", index=False)
    print(summ.round(3).to_string()); print(pd.DataFrame(sc).round(3).to_string())
    H = pd.DataFrame(hd)
    if len(H):
        print(H.groupby("site")[["hd95_standard", "hd95_ours", "hd95_net05"]].median().round(1).to_string())


if __name__ == "__main__":
    main()
