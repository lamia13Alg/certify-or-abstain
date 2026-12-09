"""Weight diagnostics (ESS, score AUC), probability-clipping sensitivity and the inductive learning curve
(weights fitted on the calibration patients and the first k target arrivals, applied to later arrivals).

    python scripts/run_cmig_extra.py --prostate data/prostate_summaries/strong --mnms runs_mnms --out results/cmig
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify, metrics  # noqa: E402
from run_cmig_review import SETS  # noqa: E402


def load(root, s, ph):
    z = np.load(os.path.join(root, s, "summaries.npz")); D = {k: z[k] for k in z.files}
    role = D["role"].copy()
    if ph != "all":
        role[D["phase"] != ph] = "excluded"
    cal, tst = np.where(role == "cal")[0], np.where(role == "test")[0]
    ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
    F, FD = losses.fnr_curve(ha, hp, D["n_pos"]), losses.fdr_curve(ha, hp)
    n = list(D["unc_names"]); x = np.log(D["unc"][:, n.index("entropy_pred")] + 1e-6)
    return F, FD, x, cal, tst


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prostate", default="data/prostate_summaries/strong")
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--out", default="results/cmig")
    ap.add_argument("--R", type=int, default=50)
    a = ap.parse_args()
    roots = {"PROSTATE": a.prostate, "MNMS": a.mnms}
    rng = np.random.default_rng(0)
    diag, ind, clip = [], [], []
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            F, FD, x, cal, tst = load(roots[root], s, ph)
            wc, wt = weights.loo_weights(x[cal], x[tst], C=1.0)
            auc = roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(tst))], np.r_[x[cal], x[tst]])
            idx, cert = certify(F, FD, cal, tst, wc, wt, af, ad)
            diag.append(dict(tag=tag, site=s, n_cal=len(cal), n_test=len(tst), score_auc=max(auc, 1 - auc),
                             ess=wc.sum() ** 2 / (wc ** 2).sum(), w_max_share=wc.max() / wc.sum(), cert=cert.mean()))
            for cp in (1e-2, 1e-3, 1e-4):
                a1, a2 = weights.loo_weights(x[cal], x[tst], C=1.0, clip_prob=cp)
                clip.append(dict(tag=tag, site=s, clip=cp, **metrics(F, FD, tst, *certify(F, FD, cal, tst, a1, a2, af, ad))))
            for k in (5, 10, 20):
                if len(tst) - k < 5:
                    continue
                res = []
                for _ in range(a.R):
                    perm = rng.permutation(tst); early, late = perm[:k], perm[k:]
                    X = np.r_[x[cal], x[early]][:, None]; mu, sd = X.mean(), X.std()
                    y = np.r_[np.zeros(len(cal)), np.ones(k)]
                    clf = LogisticRegression(C=1.0, max_iter=5000).fit((X - mu) / sd, y)
                    p = np.clip(clf.predict_proba((x[late][:, None] - mu) / sd)[:, 1], 1e-3, 1 - 1e-3)
                    wcal, _ = weights.loo_weights(x[cal], x[early], C=1.0)
                    res.append(metrics(F, FD, late, *certify(F, FD, cal, late, wcal, (len(cal) / k) * p / (1 - p), af, ad)))
                res = pd.DataFrame(res)
                ind.append(dict(tag=tag, site=s, k=k, cert=res.cert.mean(), fnr=res.fnr.mean(), fdr=res.fdr.mean()))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(diag).to_csv(os.path.join(a.out, "weight_diagnostics.csv"), index=False)
    pd.DataFrame(ind).to_csv(os.path.join(a.out, "inductive_curve.csv"), index=False)
    pd.DataFrame(clip).to_csv(os.path.join(a.out, "clip_sensitivity.csv"), index=False)
    print(pd.DataFrame(diag).round(3).to_string())


if __name__ == "__main__":
    main()
