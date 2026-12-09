"""Relative volume error of the masks each rule certifies, and patient-level acceptance for cardiac MRI
(a patient counts as accepted when both phases are certified).

    python scripts/run_cmig_volume.py --prostate data/prostate_summaries/strong --mnms runs_mnms --out results/cmig
"""
import argparse, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify  # noqa: E402
from run_cmig_review import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prostate", default="data/prostate_summaries/strong")
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--out", default="results/cmig")
    a = ap.parse_args()
    roots = {"PROSTATE": a.prostate, "MNMS": a.mnms}
    rows, pat = [], {}
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            z = np.load(os.path.join(roots[root], s, "summaries.npz"))
            D = {k: z[k] for k in z.files}
            role = D["role"].copy()
            if ph != "all":
                role[D["phase"] != ph] = "excluded"
            cal, tst = np.where(role == "cal")[0], np.where(role == "test")[0]
            ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
            F, FD = losses.fnr_curve(ha, hp, D["n_pos"]), losses.fdr_curve(ha, hp)
            V = losses.volume_curve(ha, D["voxel_volume_ml"])
            n = list(D["unc_names"]); x = np.log(D["unc"][:, n.index("entropy_pred")] + 1e-6)
            wc, wt = weights.loo_weights(x[cal], x[tst], C=1.0)
            for meth, (c1, c2) in (("standard", (np.ones(len(cal)), np.ones(len(tst)))), ("ours", (wc, wt))):
                idx, cert = certify(F, FD, cal, tst, c1, c2, af, ad)
                rve = np.abs(V[tst, idx] - D["vol_true_ml"][tst]) / D["vol_true_ml"][tst]
                rows.append({"tag": tag, "site": s, "method": meth, "cert": cert.mean(),
                             "rel_vol_err_median_certified": float(np.median(rve[cert])) if cert.any() else np.nan,
                             "rel_vol_err_mean_certified": float(rve[cert].mean()) if cert.any() else np.nan})
                if tag in ("ED", "ES"):
                    for pid, c in zip(D["patient"][tst], cert):
                        pat.setdefault((s, meth, pid), []).append(bool(c))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "volume_error.csv"), index=False)
    p = pd.DataFrame([{"site": k[0], "method": k[1], "both": all(v), "n_phase": len(v)} for k, v in pat.items()])
    g = p.groupby(["site", "method"]).agg(n_patients=("both", "size"), both_certified=("both", "mean")).reset_index()
    g.to_csv(os.path.join(a.out, "cardiac_patient_level.csv"), index=False)
    print(g.to_string())


if __name__ == "__main__":
    main()
