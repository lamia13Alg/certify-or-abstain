"""Fig. 5 of the CMIG manuscript: real prostate cases accepted or referred by the rule (clean images).

    python scripts/fig_cmig_cases.py --gpu cmig_gpu_prostate --orig data/prostate_summaries/strong --out Fig5.pdf
"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from scrc import losses, weights  # noqa: E402
from run_revision import certify  # noqa: E402

CASES = [("BIDMC_case07", "BIDMC", "referred"), ("I2CVB_case03", "I2CVB", "referred"), ("BMC_case05", "BMC", "referred"),
         ("HK_case46", "HK", "accepted"), ("UCL_case30", "UCL", "accepted")]
C_REF, C_STD, C_OURS = "#f2c12e", "#00b4d8", "#d81b60"


def decisions(orig, site):
    z = np.load(f"{orig}/{site}/summaries.npz"); D = {k: z[k] for k in z.files}
    cal, tst = np.where(D["role"] == "cal")[0], np.where(D["role"] == "test")[0]
    F, FD = losses.fnr_curve(D["hist_all"][:, 0], D["hist_pos"][:, 0], D["n_pos"]), losses.fdr_curve(D["hist_all"][:, 0], D["hist_pos"][:, 0])
    x = np.log(D["unc"][:, list(D["unc_names"]).index("entropy_pred")] + 1e-6)
    wc, wt = weights.loo_weights(x[cal], x[tst], C=1.0)
    io, co = certify(F, FD, cal, tst, wc, wt, 0.15, 0.25)
    isd, _ = certify(F, FD, cal, tst, np.ones(len(cal)), np.ones(len(tst)), 0.15, 0.25)
    nb = F.shape[1] - 1
    return {str(D["name"][t]): dict(lam_ours=io[j] / nb, lam_std=isd[j] / nb, fnr_std=F[t, isd[j]], fdr_std=FD[t, isd[j]],
                                    fnr_ours=F[t, io[j]], fdr_ours=FD[t, io[j]], logU=x[t]) for j, t in enumerate(tst)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True); ap.add_argument("--orig", default="data/prostate_summaries/strong")
    ap.add_argument("--out", default="Fig5.pdf")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axs = plt.subplots(len(CASES), 3, figsize=(7.2, 10.6), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for r, (name, site, d) in enumerate(CASES):
        row = decisions(a.orig, site)[name]; z = np.load(f"{a.gpu}/{site}/fig/{name}.npz")
        lam = row["lam_ours"] if d == "accepted" else row["lam_std"]
        k = int(np.argmax([((z["label"][i] > 0) ^ (z["mean"][i].astype(float) >= 1 - lam)).sum() / ((z["label"][i] > 0).sum() + 1)
                           for i in range(len(z["z"]))]))
        img, lab = z["image"][k].astype(float), z["label"][k] > 0
        mean = z["mean"][k].astype(float)
        pc = np.clip(mean, 1e-6, 1 - 1e-6); ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))  # binary entropy, as in U
        m_std, m_ours = mean >= 1 - row["lam_std"], mean >= 1 - row["lam_ours"]
        yy, xx = np.where(lab | m_std); cy, cx = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
        hh = int(max(yy.max() - yy.min(), xx.max() - xx.min()) / 2 + 10)
        sl = (slice(max(cy - hh, 0), min(cy + hh, img.shape[0])), slice(max(cx - hh, 0), min(cx + hh, img.shape[1])))
        for c in range(3):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
            if c < 2:
                ax.imshow(img[sl], cmap="gray", interpolation="nearest")
            if c == 0:
                ax.contour(lab[sl], levels=[0.5], colors=C_REF, linewidths=1.2)
            if c == 1:
                ax.contour(lab[sl], levels=[0.5], colors=C_REF, linewidths=1.0)
                if m_std[sl].any():
                    ax.contour(m_std[sl], levels=[0.5], colors=C_STD, linewidths=1.2)
                txt = f"CRC: FNR {row['fnr_std']:.2f}, FDR {row['fdr_std']:.2f}"
                if d == "accepted":
                    ax.contour(m_ours[sl], levels=[0.5], colors=C_OURS, linewidths=1.2, linestyles="--")
                    txt += f"\nOurs: FNR {row['fnr_ours']:.2f}, FDR {row['fdr_ours']:.2f}"
                ax.text(0.03, 0.03, txt, transform=ax.transAxes, color="white", fontsize=7, va="bottom",
                        bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.5))
            if c == 2:
                im = ax.imshow(ent[sl], cmap="magma", vmin=0, vmax=np.log(2), interpolation="nearest")
                ax.contour(lab[sl], levels=[0.5], colors="white", linewidths=0.8)
                ax.text(0.03, 0.97, f"log U = {row['logU']:.2f}", transform=ax.transAxes, color="white", fontsize=7, va="top",
                        bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.5))
        axs[r, 0].set_ylabel(f"{site}: {d}")
        axs[r, 0].text(-0.16, 1.0, "abcde"[r], transform=axs[r, 0].transAxes, fontweight="bold", fontsize=9)
    for c, t in enumerate(["MRI and reference", "Masks", "Voxel entropy of mean probability"]):
        axs[0, c].set_title(t, fontsize=8, loc="left")
    fig.legend(handles=[Line2D([0], [0], color=C_REF, lw=1.2, label="Reference"), Line2D([0], [0], color=C_STD, lw=1.2, label="Standard CRC mask"),
                        Line2D([0], [0], color=C_OURS, lw=1.2, ls="--", label="Our certified mask")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.42, 0.065), fontsize=7, frameon=False)
    cax = fig.add_axes([0.70, 0.085, 0.18, 0.008]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.35, np.log(2)]); cb.set_ticklabels(["0", "0.35", "ln 2"]); cb.ax.tick_params(labelsize=7); cb.set_label("Binary entropy (nats)", fontsize=7)
    fig.savefig(a.out, bbox_inches="tight", dpi=400)


if __name__ == "__main__":
    main()
