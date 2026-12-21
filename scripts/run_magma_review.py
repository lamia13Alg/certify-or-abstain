"""Additional analyses for the MAGMA version of the manuscript.

Reproduces, from the per-patient summaries, every number added for MAGMA:
  - Bland-Altman agreement of accepted masks (prostate volume, LV end-diastolic volume, EF)
  - label-free volume check (central 80/90/95/99% of source volumes)
  - small target audit at BMC, BIDMC, I2CVB, UCL (k = 0, 3, 5, 8 labeled target patients, 200 draws)
  - centre-level ESS check (minimum 10, 15, 20) and gate-then-rule hybrid (90th percentile)
  - cardiac target sweep against EF error, strict end-systole targets (0.10, 0.20)
  - UCL failure analysis and out-of-mask uncertainty score
  - Monte Carlo spread of the EF as a predictor of EF error

Usage:
  python scripts/run_magma_review.py --prostate data/prostate_summaries/strong \
      --mnms /path/to/mnms_summaries --out results/magma

The M&Ms summaries are not distributed (data-use agreement); regenerate them with the released
scripts after obtaining the data. Outputs contain no patient identifiers.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify  # noqa: E402

PROSTATE = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]
CARDIAC = ["C1", "C2", "C3", "C4", "C5"]
TARGETS = {"P": (0.15, 0.25), "ED": (0.15, 0.25), "ES": (0.25, 0.35)}
LAMBDA_DEFAULT = 500  # grid index of threshold 0.5


def load(root, site, phase):
    z = np.load(os.path.join(root, site, "summaries.npz"))
    D = {k: z[k] for k in z.files}
    role = D["role"].copy()
    if phase != "all":
        role[D["phase"] != phase] = "excluded"
    cal, tst = np.where(role == "cal")[0], np.where(role == "test")[0]
    ha, hp = D["hist_all"][:, 0], D["hist_pos"][:, 0]
    F, FD = losses.fnr_curve(ha, hp, D["n_pos"]), losses.fdr_curve(ha, hp)
    V = losses.volume_curve(ha, D["voxel_volume_ml"])
    x = np.log(D["unc"][:, list(D["unc_names"]).index("entropy_pred")] + 1e-6)
    return dict(D=D, F=F, FD=FD, V=V, x=x, cal=cal, tst=tst)


def settings(args):
    for s in PROSTATE:
        yield "P", s, load(args.prostate, s, "all")
    for ph in ["ED", "ES"]:
        for s in CARDIAC:
            yield ph, s, load(args.mnms, s, ph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prostate", required=True)
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--out", default="results/magma")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    S = {(t, s): d for t, s, d in settings(args)}

    # decisions of the rule (leave-one-out weights, C = 1)
    for (t, s), d in S.items():
        d["wc"], d["wt"] = weights.loo_weights(d["x"][d["cal"]], d["x"][d["tst"]], C=1.0)
        d["io"], d["co"] = certify(d["F"], d["FD"], d["cal"], d["tst"], d["wc"], d["wt"], *TARGETS[t])

    # 1. Bland-Altman of accepted masks
    rows, ba = [], []
    for (t, s), d in S.items():
        A = d["co"].astype(bool)
        for j, i in enumerate(d["tst"]):
            rows.append(dict(tag=t, site=s, key=str(d["D"]["patient"][i]) if t != "P" else j, accepted=A[j],
                             v_true=d["D"]["vol_true_ml"][i], v_ours=d["V"][i, d["io"][j]]))
    pv = pd.DataFrame(rows)
    for t in ["P", "ED", "ES"]:
        a = pv[(pv.tag == t) & pv.accepted]
        diff = (a.v_ours - a.v_true) / ((a.v_ours + a.v_true) / 2) * 100
        ba.append(dict(quantity=f"volume_{t}", n=len(a), bias=diff.mean(), loa_lo=diff.mean() - 1.96 * diff.std(ddof=1),
                       loa_hi=diff.mean() + 1.96 * diff.std(ddof=1)))
    c = pv[pv.tag != "P"].pivot_table(index=["site", "key"], columns="tag", values=["v_true", "v_ours", "accepted"],
                                      aggfunc="first").dropna()
    both = c[(c[("accepted", "ED")] == True) & (c[("accepted", "ES")] == True)]  # noqa: E712
    ef = lambda col: (both[(col, "ED")] - both[(col, "ES")]) / both[(col, "ED")] * 100  # noqa: E731
    dEF = ef("v_ours") - ef("v_true")
    ba.append(dict(quantity="EF_points", n=len(dEF), bias=dEF.mean(), loa_lo=dEF.mean() - 1.96 * dEF.std(ddof=1),
                   loa_hi=dEF.mean() + 1.96 * dEF.std(ddof=1), share_abs_gt5=(dEF.abs() > 5).mean()))
    pd.DataFrame(ba).to_csv(os.path.join(args.out, "bland_altman.csv"), index=False)

    # 2. volume check (several widths), ESS check, hybrid
    vc, hy = [], []
    for (t, s), d in S.items():
        A = d["co"].astype(bool); fn = d["F"][d["tst"], d["io"]]; fd = d["FD"][d["tst"], d["io"]]
        lv = np.log(d["V"][:, LAMBDA_DEFAULT] + 1e-6)
        for cov in [0.80, 0.90, 0.95, 0.99]:
            lo, hi = np.quantile(lv[d["cal"]], [(1 - cov) / 2, 1 - (1 - cov) / 2])
            fl = (lv[d["tst"]] < lo) | (lv[d["tst"]] > hi); A2 = A & ~fl
            vc.append(dict(range=cov, tag=t, site=s, accepted=A.mean(), accepted_check=A2.mean(), flagged=fl.mean(),
                           jFNR=(fn * A).mean(), jFNR_check=(fn * A2).mean(), jFDR=(fd * A).mean(), jFDR_check=(fd * A2).mean()))
        ess = d["wc"].sum() ** 2 / (d["wc"] ** 2).sum()
        G = d["x"][d["tst"]] <= np.quantile(d["x"][d["cal"]], 0.90); H = A & G
        r = dict(tag=t, site=s, ess=ess, accepted=A.mean(), accepted_hybrid=H.mean(), jFNR=(fn * A).mean(),
                 jFNR_hybrid=(fn * H).mean(), jFDR=(fd * A).mean(), jFDR_hybrid=(fd * H).mean(),
                 cFNR=fn[A].mean() if A.any() else np.nan, cFNR_hybrid=fn[H].mean() if H.any() else np.nan)
        for m in [10, 15, 20]:
            r[f"accepted_ess{m}"] = A.mean() if ess >= m else 0.0
        hy.append(r)
    pd.DataFrame(vc).to_csv(os.path.join(args.out, "volume_check.csv"), index=False)
    pd.DataFrame(hy).to_csv(os.path.join(args.out, "ess_and_hybrid.csv"), index=False)

    # 3. small target audit (per centre, fixed seed)
    au = []
    for s in ["BIDMC", "BMC", "I2CVB", "UCL"]:
        d = S[("P", s)]; rng = np.random.default_rng(0)
        for k in [0, 3, 5, 8]:
            acc, jf, jd = [], [], []
            for _ in range(200 if k else 1):
                perm = rng.permutation(len(d["tst"])); lab, ev = d["tst"][perm[:k]], d["tst"][perm[k:]]
                c2 = np.r_[d["cal"], lab]
                a1, a2 = weights.loo_weights(d["x"][c2], d["x"][ev], C=1.0)
                i2, cc = certify(d["F"], d["FD"], c2, ev, a1, a2, 0.15, 0.25); B = cc.astype(bool)
                acc.append(B.mean()); jf.append((d["F"][ev, i2] * B).mean()); jd.append((d["FD"][ev, i2] * B).mean())
            acc = np.array(acc)
            au.append(dict(centre=s, k=k, acc_mean=acc.mean(), acc_sd=acc.std(), share_no_acceptance=(acc == 0).mean(),
                           jFNR_mean=np.mean(jf), jFNR_max=np.max(jf), jFDR_mean=np.mean(jd), jFDR_max=np.max(jd)))
    pd.DataFrame(au).to_csv(os.path.join(args.out, "target_audit.csv"), index=False)

    # 4. cardiac target sweep vs EF error; strict end-systole targets
    sw = []
    for afn in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
        recs = []
        for s in CARDIAC:
            out = {}
            for ph, a_fn in [("ED", afn), ("ES", afn + 0.10)]:
                d = S[(ph, s)]
                io, co = certify(d["F"], d["FD"], d["cal"], d["tst"], d["wc"], d["wt"], a_fn, a_fn + 0.10)
                for j, i in enumerate(d["tst"]):
                    out.setdefault(d["D"]["patient"][i], {})[ph] = (bool(co[j]), d["V"][i, io[j]], d["D"]["vol_true_ml"][i])
            for v in out.values():
                if "ED" in v and "ES" in v:
                    e = (v["ED"][1] - v["ES"][1]) / v["ED"][1] * 100; et = (v["ED"][2] - v["ES"][2]) / v["ED"][2] * 100
                    recs.append((v["ED"][0] and v["ES"][0], abs(e - et)))
        r = np.array(recs, dtype=float); A = r[:, 0].astype(bool)
        sw.append(dict(fnr_target_ED=afn, fnr_target_ES=afn + 0.10, accepted_both=A.mean(),
                       EF_err_median=np.median(r[A, 1]), EF_err_gt5=(r[A, 1] > 5).mean(), EF_err_p90=np.quantile(r[A, 1], 0.9)))
    pd.DataFrame(sw).to_csv(os.path.join(args.out, "target_sweep_EF.csv"), index=False)
    st = []
    for s in CARDIAC:
        d = S[("ES", s)]
        for name, (a, b) in [("ours", (d["wc"], d["wt"])), ("standard", (np.ones(len(d["cal"])), np.ones(len(d["tst"]))))]:
            _, co = certify(d["F"], d["FD"], d["cal"], d["tst"], a, b, 0.10, 0.20)
            st.append(dict(site=s, method=name, accepted=co.mean()))
    pd.DataFrame(st).to_csv(os.path.join(args.out, "es_strict_targets.csv"), index=False)

    # 5. UCL failure analysis and out-of-mask uncertainty
    d = S[("P", "UCL")]
    rel = (d["V"][d["tst"], d["io"]] - d["D"]["vol_true_ml"][d["tst"]]) / d["D"]["vol_true_ml"][d["tst"]]
    dice = losses.dice_curve(d["D"]["hist_all"][:, 0], d["D"]["hist_pos"][:, 0], d["D"]["n_pos"])
    ucl = dict(n=len(d["tst"]), dice=dice[d["tst"], d["io"]].mean(), fnr=d["F"][d["tst"], d["io"]].mean(),
               fdr=d["FD"][d["tst"], d["io"]].mean(), rel_vol_err_median=np.median(rel), share_below_minus15=(rel < -0.15).mean(),
               logU_target_median=np.median(d["x"][d["tst"]]), logU_source_median=np.median(d["x"][d["cal"]]))
    pd.DataFrame([ucl]).to_csv(os.path.join(args.out, "ucl_failure.csv"), index=False)

    def out_of_mask(D):
        h = D["hist_all"][:, 0].astype(float); nb = h.shape[1]
        cen = (np.arange(nb) + 0.5) / nb
        return np.log((h[:, (cen >= 0.1) & (cen < 0.5)].sum(1) + 1) / (h[:, cen >= 0.5].sum(1) + 1))
    om = []
    for s in PROSTATE:
        d = S[("P", s)]; o = out_of_mask(d["D"])
        y = np.r_[np.zeros(len(d["cal"])), np.ones(len(d["tst"]))]
        om.append(dict(site=s, auc_target_vs_source=roc_auc_score(y, np.r_[o[d["cal"]], o[d["tst"]]]),
                       spearman_with_fnr=spearmanr(o[d["tst"]], d["F"][d["tst"], LAMBDA_DEFAULT])[0]))
    pd.DataFrame(om).to_csv(os.path.join(args.out, "out_of_mask_score.csv"), index=False)

    # 6. Monte Carlo spread of the EF
    rows = []
    for s in CARDIAC:
        z = np.load(os.path.join(args.mnms, s, "summaries.npz")); D = {k: z[k] for k in z.files}
        df = pd.DataFrame(dict(p=D["patient"], ph=D["phase"], role=D["role"]))
        vs, vt = D["vol_samples_ml"], D["vol_true_ml"]
        for _, g in df.groupby("p"):
            if set(g.ph) != {"ED", "ES"} or g.role.iloc[0] != "test":
                continue
            ie, ies = g.index[g.ph == "ED"][0], g.index[g.ph == "ES"][0]
            efs = (vs[ie, :8] - vs[ies, :8]) / vs[ie, :8] * 100
            efm = (vs[ie, :8].mean() - vs[ies, :8].mean()) / vs[ie, :8].mean() * 100
            eft = (vt[ie] - vt[ies]) / vt[ie] * 100
            rows.append(dict(site=s, ef_sd=efs.std(ddof=1), err=abs(efm - eft)))
    E = pd.DataFrame(rows)
    thr = E.ef_sd.quantile(0.8)
    pd.DataFrame([dict(n=len(E), auc_err_gt5=roc_auc_score(E.err > 5, E.ef_sd), spearman=spearmanr(E.ef_sd, E.err)[0],
                       share_gt5_all=(E.err > 5).mean(), share_gt5_after_referring_top20=(E.err[E.ef_sd <= thr] > 5).mean())]
                 ).to_csv(os.path.join(args.out, "ef_mc_spread.csv"), index=False)
    print("written to", args.out)


if __name__ == "__main__":
    main()
