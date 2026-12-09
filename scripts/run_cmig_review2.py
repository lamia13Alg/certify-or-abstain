"""Second round of CMIG revision analyses (CPU only, from the stored summaries).

--what check     : decisions with and without the explicit empty-lower-set check (must be identical)
--what delta     : conditional shift delta_hat(lambda) on a grid of thresholds, linear and quadratic fits,
                   bootstrap intervals (Assumption 1 diagnostic beyond lambda = 0.5)
--what extras    : sentinel (empty predicted mask) counts, size of the FDR envelope correction,
                   macro-averaged coverage, targets needed to accept half of each referred centre
--what gateboot  : perturbed prostate images: bootstrap of the matched-coverage gate with the quantile
                   re-estimated in every resample, and paired difference gate - ours (needs --gpu)
--what gatemean  : the same, with one set of patient resamples shared by all 15 perturbations, to give an
                   interval for the difference averaged over the perturbations (needs --gpu)

    python scripts/run_cmig_review2.py --what delta --mnms ../mnms --out results/cmig/review2
"""
import argparse, os, sys, zlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, twosided, weights  # noqa: E402
from scrc.crc import weighted_crc_index  # noqa: E402
from run_revision import certify, metrics, gate  # noqa: E402
from run_cmig_review import SETS, load  # noqa: E402

LGRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def all_settings(roots):
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            yield tag, s, af, ad, load(roots[root], s, ph)


def old_certify(F, FD, cal, tst, wc, wt, af, ad):
    lo = np.asarray(weighted_crc_index(F[cal], wc, wt, af))
    hi = twosided.weighted_crc_upper_index(twosided.fdr_envelope(FD[cal]), wc, wt, ad)
    return np.broadcast_to(lo <= hi, (len(tst),))


def dhat(L, x, cal, tst, deg):
    A = np.vander(x[cal, 0], deg + 1)
    beta = np.linalg.lstsq(A, L[cal], rcond=None)[0]
    return float(np.mean(L[tst] - np.vander(x[tst, 0], deg + 1) @ beta))


def run_delta(roots, B):
    rows = []
    for tag, s, af, ad, S in all_settings(roots):
        F, FD, x, cal, tst = S["F"], twosided.fdr_envelope(S["FD"]), S["x"], S["cal"], S["tst"]
        rng = np.random.default_rng(zlib.crc32(f"delta{tag}{s}".encode()))
        bs = [(rng.choice(cal, len(cal)), rng.choice(tst, len(tst))) for _ in range(B)]
        for lam in LGRID:
            k = int(round(lam * (F.shape[1] - 1)))
            for loss, L in (("fnr", F[:, k]), ("fdr", FD[:, k])):
                for deg in (1, 2):
                    pt = dhat(L, x, cal, tst, deg)
                    bt = np.array([dhat(L, x, c, t, deg) for c, t in bs])
                    rows.append(dict(tag=tag, site=s, lam=lam, loss=loss, fit="linear" if deg == 1 else "quadratic",
                                     d=pt, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975)))
    D = pd.DataFrame(rows); D["sig"] = (D.lo > 0) | (D.hi < 0)
    return D


def run_check(roots):
    rows = []
    for tag, s, af, ad, S in all_settings(roots):
        F, FD, x, cal, tst = S["F"], S["FD"], S["x"], S["cal"], S["tst"]
        for meth in ("standard", "ours"):
            if meth == "standard":
                wc, wt = np.ones(len(cal)), np.ones(len(tst))
            else:
                wc, wt = weights.loo_weights(x[cal, 0], x[tst, 0], C=1.0)
            new = certify(F, FD, cal, tst, wc, wt, af, ad)[1]
            old = old_certify(F, FD, cal, tst, wc, wt, af, ad)
            rows.append(dict(tag=tag, site=s, method=meth, n=len(tst), changed=int((new != old).sum())))
    return pd.DataFrame(rows)


def run_extras(roots, prost_root):
    # 1) sentinel counts (empty predicted mask -> U = 1)
    sent = []
    for tag, root, sites, ph, af, ad in SETS:
        for s in sites:
            z = np.load(os.path.join(roots[root], s, "summaries.npz"))
            u = z["unc"][:, list(z["unc_names"]).index("entropy_pred")]
            role = z["role"].copy()
            if ph != "all":
                role[z["phase"] != ph] = "excluded"
            sent.append(dict(tag=tag, site=s, n_cal_sentinel=int(((u >= 1) & (role == "cal")).sum()),
                             n_test_sentinel=int(((u >= 1) & (role == "test")).sum()),
                             n_cal=int((role == "cal").sum()), n_test=int((role == "test").sum())))
    # 2) FDR envelope: how often and how much the running maximum exceeds the raw FDR
    env, macro, need = [], [], []
    for tag, s, af, ad, S in all_settings(roots):
        F, FD, x, cal, tst = S["F"], S["FD"], S["x"], S["cal"], S["tst"]
        pts = np.r_[cal, tst]
        E = twosided.fdr_envelope(FD[pts]); gap = E - FD[pts]
        wc, wt = weights.loo_weights(x[cal, 0], x[tst, 0], C=1.0)
        idx, cert = certify(F, FD, cal, tst, wc, wt, af, ad)
        g_at = (twosided.fdr_envelope(FD[tst]) - FD[tst])[np.arange(len(tst)), idx][cert]
        env.append(dict(tag=tag, site=s, frac_points_gap=float((gap > 1e-9).mean()),
                        frac_patients_any_gap=float((gap > 1e-9).any(1).mean()), max_gap=float(gap.max()),
                        mean_gap_where_pos=float(gap[gap > 1e-9].mean()) if (gap > 1e-9).any() else 0.0,
                        max_gap_at_certified_threshold=float(g_at.max()) if len(g_at) else np.nan))
        # 3) targets needed (scaled jointly) to accept at least half / all patients of the centre
        for kappa in np.round(np.arange(1.0, 4.001, 0.05), 2):
            a1, a2 = min(af * kappa, 0.99), min(ad * kappa, 0.99)
            c = certify(F, FD, cal, tst, wc, wt, a1, a2)[1].mean()
            need.append(dict(tag=tag, site=s, kappa=kappa, a_fnr=a1, a_fdr=a2, cert=c))
    N = pd.DataFrame(need)
    nd = []
    for (tag, s), g in N.groupby(["tag", "site"], sort=False):
        f = lambda thr: g[g.cert >= thr].kappa.min() if (g.cert >= thr).any() else np.nan  # noqa: E731
        nd.append(dict(tag=tag, site=s, cert_at_1=float(g[g.kappa == 1.0].cert.iloc[0]), kappa_half=f(0.5), kappa_all=f(1.0)))
    # 4) macro-averaged coverage per organ / phase, from the Table 4 point estimates
    for f in ("P", "ED", "ES"):
        R = pd.read_csv(f"results/cmig/boot_copy/rev_{f}.csv")
        for meth, g in R.groupby("method"):
            macro.append(dict(tag=f, method=meth, macro_cert=g.cert.mean(), micro_cert=np.average(g.cert, weights=g.n_test),
                              n_centres_all_referred=int((g.cert == 0).sum())))
    return pd.DataFrame(sent), pd.DataFrame(env), pd.DataFrame(nd), pd.DataFrame(macro)


def run_gateboot(gpu, orig, B):
    from run_cmig_perturb import combined, SITES, AF, AD
    import glob
    conds = ["clean"] + [os.path.basename(f)[5:-4] for f in sorted(glob.glob(f"{gpu}/BIDMC/summ_*.npz")) if "clean" not in f]
    qgrid = np.round(np.arange(0.05, 1.0001, 0.0025), 4)
    site_rows, pool_rows = [], []
    for c in conds:
        D = {s: combined(orig, gpu, s, c) for s in SITES}
        rng = np.random.default_rng(zlib.crc32(f"gateboot{c}".encode()))
        per_site = {s: {"gate": [], "ours": []} for s in SITES}
        pool = []
        for b in range(B + 1):  # b = 0: original data (point estimate)
            draw, ours = {}, {}
            for s in SITES:
                d = D[s]
                cb, tb = (d["cal"], d["tst"]) if b == 0 else (rng.choice(d["cal"], len(d["cal"])), rng.choice(d["tst"], len(d["tst"])))
                draw[s] = (cb, tb)
                wc, wt = weights.loo_weights(d["x"][cb, 0], d["x"][tb, 0], C=1.0, groups=None if b == 0 else np.r_[cb, tb])
                ours[s] = certify(d["F"], d["FD"], cb, tb, wc, wt, AF, AD)
            N = sum(len(draw[s][1]) for s in SITES)
            tgt = sum(ours[s][1].sum() for s in SITES) / N
            cache = {}

            def cov(j):
                if j not in cache:
                    res = {s: gate(D[s]["F"], D[s]["FD"], D[s]["x"], draw[s][0], draw[s][1], AF, AD, qgrid[j]) for s in SITES}
                    cache[j] = (sum(r[1].sum() for r in res.values()) / N, res)
                return cache[j][0]
            lo_j, hi_j = 0, len(qgrid) - 1  # coverage is non-decreasing in q: first index with cov >= tgt
            while lo_j < hi_j:
                mid = (lo_j + hi_j) // 2
                if cov(mid) >= tgt:
                    hi_j = mid
                else:
                    lo_j = mid + 1
            cands = [j for j in (lo_j - 1, lo_j) if 0 <= j < len(qgrid)]
            j = min(cands, key=lambda j: (abs(cov(j) - tgt), -qgrid[j]))
            gres = cache[j][1]
            num = {"gate": [0.0, 0.0, 0.0], "ours": [0.0, 0.0, 0.0]}
            for s in SITES:
                d = D[s]; tb = draw[s][1]
                for meth, (idx, cert) in (("gate", gres[s]), ("ours", ours[s])):
                    m = metrics(d["F"], d["FD"], tb, idx, cert)
                    per_site[s][meth].append(m)
                    num[meth][0] += m["fnr"] * len(tb); num[meth][1] += m["fdr"] * len(tb); num[meth][2] += m["cert"] * len(tb)
            acc = {k: (v[0] / v[2] if v[2] > 0 else np.nan, v[1] / v[2] if v[2] > 0 else np.nan) for k, v in num.items()}
            pool.append(dict(b=b, q=qgrid[j], cov_ours=tgt, cov_gate=num["gate"][2] / N,
                             fnr_acc_gate=acc["gate"][0], fnr_acc_ours=acc["ours"][0],
                             fdr_acc_gate=acc["gate"][1], fdr_acc_ours=acc["ours"][1]))
        P = pd.DataFrame(pool); P["d_fnr"] = P.fnr_acc_gate - P.fnr_acc_ours; P["d_fdr"] = P.fdr_acc_gate - P.fdr_acc_ours
        bt = P[P.b > 0]
        pool_rows.append(dict(cond=c, q=P.q.iloc[0], cov=P.cov_ours.iloc[0],
                              d_fnr=P.d_fnr.iloc[0], d_fnr_lo=bt.d_fnr.quantile(.025), d_fnr_hi=bt.d_fnr.quantile(.975),
                              d_fdr=P.d_fdr.iloc[0], d_fdr_lo=bt.d_fdr.quantile(.025), d_fdr_hi=bt.d_fdr.quantile(.975),
                              q_lo=bt.q.quantile(.025), q_hi=bt.q.quantile(.975)))
        for s in SITES:
            for meth in ("gate", "ours"):
                V = pd.DataFrame(per_site[s][meth]); pt, bv = V.iloc[0], V.iloc[1:]
                site_rows.append(dict(cond=c, site=s, method=meth, fnr=pt.fnr, fdr=pt.fdr, cert=pt.cert,
                                      fnr_lo=bv.fnr.quantile(.025), fdr_lo=bv.fdr.quantile(.025)))
        print(c, pool_rows[-1], flush=True)
    S = pd.DataFrame(site_rows); S["sig"] = (S.fnr_lo > AF) | (S.fdr_lo > AD)
    S["above"] = (S.fnr > AF + 1e-12) | (S.fdr > AD + 1e-12)
    return S, pd.DataFrame(pool_rows)


def matched(D, draw, SITES, AF, AD, qgrid):
    """Our rule and the gate at matched pooled coverage on given (cal, tst) draws; pooled risks among accepted."""
    ours = {}
    for s_ in SITES:
        d = D[s_]; cb, tb = draw[s_]
        wc, wt = weights.loo_weights(d["x"][cb, 0], d["x"][tb, 0], C=1.0, groups=np.r_[cb, tb])
        ours[s_] = certify(d["F"], d["FD"], cb, tb, wc, wt, AF, AD)
    N = sum(len(draw[s_][1]) for s_ in SITES); tgt = sum(ours[s_][1].sum() for s_ in SITES) / N
    cache = {}

    def cov(j):
        if j not in cache:
            res = {s_: gate(D[s_]["F"], D[s_]["FD"], D[s_]["x"], draw[s_][0], draw[s_][1], AF, AD, qgrid[j]) for s_ in SITES}
            cache[j] = (sum(r[1].sum() for r in res.values()) / N, res)
        return cache[j][0]
    lo_j, hi_j = 0, len(qgrid) - 1
    while lo_j < hi_j:
        mid = (lo_j + hi_j) // 2
        if cov(mid) >= tgt:
            hi_j = mid
        else:
            lo_j = mid + 1
    j = min([j for j in (lo_j - 1, lo_j) if 0 <= j < len(qgrid)], key=lambda j: (abs(cov(j) - tgt), -qgrid[j]))
    out = {}
    for meth, res in (("gate", cache[j][1]), ("ours", ours)):
        fn = fd = k = 0.0
        for s_ in SITES:
            d = D[s_]; tb = draw[s_][1]; idx, cert = res[s_]
            fn += float((d["F"][tb, idx] * cert).sum()); fd += float((d["FD"][tb, idx] * cert).sum()); k += float(cert.sum())
        out[meth] = (fn / k if k else np.nan, fd / k if k else np.nan)
    return out


def run_gatemean(gpu, orig, B):
    from run_cmig_perturb import combined, SITES, AF, AD
    import glob
    conds = [os.path.basename(f)[5:-4] for f in sorted(glob.glob(f"{gpu}/BIDMC/summ_*.npz")) if "clean" not in f]
    qgrid = np.round(np.arange(0.05, 1.0001, 0.0025), 4)
    D = {c: {s_: combined(orig, gpu, s_, c) for s_ in SITES} for c in conds}
    ref = D[conds[0]]
    for c in conds:  # same patients in the same order in every condition
        for s_ in SITES:
            assert np.array_equal(D[c][s_]["cal"], ref[s_]["cal"]) and np.array_equal(D[c][s_]["tst"], ref[s_]["tst"])
    rng = np.random.default_rng(20261209)
    rows = []
    for b in range(B + 1):
        draw = {s_: ((ref[s_]["cal"], ref[s_]["tst"]) if b == 0 else
                     (rng.choice(ref[s_]["cal"], len(ref[s_]["cal"])), rng.choice(ref[s_]["tst"], len(ref[s_]["tst"]))))
                for s_ in SITES}
        for c in conds:
            o = matched(D[c], draw, SITES, AF, AD, qgrid)
            rows.append(dict(b=b, cond=c, d_fnr=o["gate"][0] - o["ours"][0], d_fdr=o["gate"][1] - o["ours"][1]))
        if b % 50 == 0:
            print("resample", b, flush=True)
    R = pd.DataFrame(rows)
    M = R.groupby("b")[["d_fnr", "d_fdr"]].mean()  # mean over perturbations (NaN-free conditions only)
    n_neg = R.groupby("b").d_fnr.apply(lambda v: int((v < 0).sum()))
    pt, bt = M.loc[0], M.loc[1:]
    summ = pd.DataFrame([dict(mean_d_fnr=pt.d_fnr, lo=bt.d_fnr.quantile(.025), hi=bt.d_fnr.quantile(.975),
                              mean_d_fdr=pt.d_fdr, fdr_lo=bt.d_fdr.quantile(.025), fdr_hi=bt.d_fdr.quantile(.975),
                              n_cond_gate_lower_fnr=int(n_neg.loc[0]), B=B)])
    return R, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--what", required=True, choices=["check", "delta", "extras", "gateboot", "gatemean"])
    ap.add_argument("--prostate", default="data/prostate_summaries/strong")
    ap.add_argument("--mnms", required=True)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--out", default="results/cmig/review2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    roots = {"PROSTATE": a.prostate, "MNMS": a.mnms}
    if a.what == "check":
        R = run_check(roots); R.to_csv(f"{a.out}/empty_lower_check.csv", index=False); print(R.changed.sum(), "changed decisions")
    elif a.what == "delta":
        run_delta(roots, a.B).to_csv(f"{a.out}/delta_grid.csv", index=False)
    elif a.what == "extras":
        for name, df in zip(("sentinel", "envelope_gap", "targets_needed", "macro_coverage"), run_extras(roots, a.prostate)):
            df.to_csv(f"{a.out}/{name}.csv", index=False); print(name); print(df.round(3).to_string())
    elif a.what == "gatemean":
        R, summ = run_gatemean(a.gpu, a.prostate, a.B)
        R.to_csv(f"{a.out}/perturb_gate_mean_resamples.csv", index=False); summ.to_csv(f"{a.out}/perturb_gate_mean.csv", index=False)
        print(summ.round(4).to_string())
    else:
        S, P = run_gateboot(a.gpu, a.prostate, a.B)
        S.to_csv(f"{a.out}/perturb_gate_sites.csv", index=False); P.to_csv(f"{a.out}/perturb_gate_vs_ours.csv", index=False)


if __name__ == "__main__":
    main()
