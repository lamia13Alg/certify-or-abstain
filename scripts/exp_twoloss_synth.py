"""Synthetic two-sided experiment: antagonistic FNR / FDR curves (CMIG revision, Supplementary S14).

Per patient, FNR(lambda) = (1 - lambda) ** (5 exp(-h)) is non-increasing and FDR(lambda) = lambda ** (5 exp(-g))
is non-decreasing on lambda in [0, 1]; at the source, the mean curves meet both targets (0.15, 0.25) for lambda in [0.39, 0.74].
Score U ~ N(0, 1) at the source and N(s, 1) at the target; h = 0.8 U + 0.2 eps1 and g = 0.6 U + 0.2 eps2,
so uncertain patients are harder on both sides and the admissible interval narrows or vanishes.
Scenarios: gaussian shifts s in {0, 0.5, 1, 1.5, 2}; noisy score (h, g driven by a latent V, U = V + N(0, 1));
confident errors (20% of target patients with h + 1 and an unchanged score).
Rules: two-sided standard CRC; uncertainty gate with q matched to the coverage of our rule; our rule
(leave-one-out logistic weights on 60 calibration and 40 unlabeled target scores). Evaluation on 300 target patients.

    python scripts/exp_twoloss_synth.py --reps 300 --out results/cmig/review2
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scrc import twosided, weights  # noqa: E402

LAM = np.linspace(0, 1, 401)
QS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
AF, AD = 0.15, 0.25


def draw(n, scen, s, target, rng):
    u = rng.normal(s if target else 0.0, 1.0, n)
    v = u
    if scen == "noisy score":
        u = v + rng.normal(0, 1, n)
    h = 0.8 * v + 0.2 * rng.normal(size=n)
    g = 0.6 * v + 0.2 * rng.normal(size=n)
    if scen == "confident errors" and target:
        h = h + (rng.random(n) < 0.2) * 1.0
    F = (1 - LAM[None, :]) ** (5 * np.exp(-h))[:, None]
    FD = LAM[None, :] ** (5 * np.exp(-g))[:, None]
    return u, F, FD


def summ(F, FD, idx, cert):
    i = np.arange(len(idx)); idx = np.clip(idx, 0, len(LAM) - 1)
    fn, fd = F[i, idx] * cert, FD[i, idx] * cert
    k = cert.sum()
    return [cert.mean(), fn.mean(), fd.mean(), fn.sum() / k if k else np.nan, fd.sum() / k if k else np.nan]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", default="results/cmig/review2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    grid = [("gaussian", s) for s in (0.0, 0.5, 1.0, 1.5, 2.0)] + [("noisy score", 1.0), ("confident errors", 1.0)]
    rows = []
    for scen, s in grid:
        O, S, G = [], [], []
        for r in range(a.reps):
            rng = np.random.default_rng(104729 * r + int(100 * s) + sum(map(ord, scen)))
            uc, Fc, FDc = draw(60, scen, s, False, rng)
            ut, _, _ = draw(40, scen, s, True, rng)
            ue, Fe, FDe = draw(300, scen, s, True, rng)
            wc, _ = weights.loo_weights(uc, ut, C=1.0)
            z = np.r_[uc, ut]; mu, sd = z.mean(), z.std()
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(((z - mu) / sd)[:, None], np.r_[np.zeros(60), np.ones(40)])
            p = np.clip(clf.predict_proba(((ue - mu) / sd)[:, None])[:, 1], 1e-3, 1 - 1e-3)
            we = (60 / 40) * p / (1 - p)
            idx, cert = twosided.certify_or_abstain(Fc, FDc, wc, we, AF, AD)
            O.append(summ(Fe, FDe, np.broadcast_to(idx, (300,)), np.broadcast_to(cert, (300,))))
            idx, cert = twosided.certify_or_abstain(Fc, FDc, np.ones(60), np.ones(300), AF, AD)
            S.append(summ(Fe, FDe, np.broadcast_to(idx, (300,)), np.broadcast_to(cert, (300,))))
            g = []
            for q in QS:
                t = np.quantile(uc, q); k = uc <= t
                if k.sum() >= 5:
                    idx, cert = twosided.certify_or_abstain(Fc[k], FDc[k], np.ones(k.sum()), np.ones(300), AF, AD)
                    cert = np.broadcast_to(cert, (300,)) & (ue <= t)
                else:
                    idx, cert = np.zeros(300, int), np.zeros(300, bool)
                g.append(summ(Fe, FDe, np.broadcast_to(idx, (300,)), cert))
            G.append(g)
        O, S, G = np.array(O, float), np.array(S, float), np.array(G, float)
        jm = int(np.argmin(np.abs(G[:, :, 0].mean(0) - O[:, 0].mean())))
        row = {"scenario": scen, "shift": s}
        for name, M in (("std", S), ("gate", G[:, jm, :]), ("ours", O)):
            row.update({f"{name}_cert": M[:, 0].mean(), f"{name}_fnr": M[:, 1].mean(), f"{name}_fdr": M[:, 2].mean(),
                        f"{name}_fnr_acc": np.nanmean(M[:, 3]), f"{name}_fdr_acc": np.nanmean(M[:, 4])})
        row["gate_q"] = QS[jm]
        se = lambda v: v.std() / np.sqrt(len(v))  # noqa: E731
        row["ours_fnr_se"], row["ours_fdr_se"] = se(O[:, 1]), se(O[:, 2])
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "twoloss_synth.csv"), index=False)


if __name__ == "__main__":
    main()
