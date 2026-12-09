"""Inference for one fold: stochastic probability maps -> patient-level summaries.

For every calibration (source) and test (target) patient:
  * a deterministic pass (eval mode) that also records the bottleneck embedding
  * K MC-dropout passes (alternating left-right flip TTA)
  * summary (score histograms for several beta, volumes, uncertainty features)

Everything the conformal layer needs is stored in  <run>/summaries.npz  (a few MB),
so the GPU is used once and all conformal experiments run on CPU.

    python scripts/infer_summaries.py --data /kaggle/working/prostate_npz --run /kaggle/working/runs/BIDMC --mc 8

Controlled image perturbation of the processed patients (CMIG revision), e.g. target patients only:
    python scripts/infer_summaries.py ... --roles test --perturb noise:0.25 --out_name summ_noise_0.25.npz --save_maps 0
Figure crops (3 axial slices around the reference mask, every processed patient):
    python scripts/infer_summaries.py ... --roles test --fig_dir <dir>
Number of MC samples (CMIG revision): one run of max(K) passes, summaries for the first K of them
(deterministic pass + K MC passes, flips alternating), and mean probability maps of target patients for HD95:
    python scripts/infer_summaries.py ... --mc_subsets 4 8 16 32 --prob_dir <dir> --prob_k 8 --save_maps 0
"""
import argparse
import os
import zlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scrc.summary import stack_summaries, summarize_case  # noqa: E402
from seg.nets import sliding_window  # noqa: E402
from seg.common import EmbeddingHook, build_model, enable_mc_dropout, load_cases, load_json  # noqa: E402


def perturb(img, spec, seed):
    """Test-time image perturbation, then re-standardisation as in preprocessing.
    spec 'type:level' with type in noise (std, on the standardised image), blur (in-plane Gaussian sigma, voxels),
    lowres (in-plane down-sampling factor, then back), bias (multiplicative field strength), gamma (exponent on
    the min-max normalised image)."""
    from scipy.ndimage import gaussian_filter, zoom
    from seg.common import _bias_field
    kind, level = spec.split(":"); level = float(level)
    rng = np.random.default_rng(seed)
    img = img.astype(np.float32)
    if kind == "noise":
        img = img + rng.normal(0, level, img.shape).astype(np.float32)
    elif kind == "blur":
        img = gaussian_filter(img, sigma=(0, level, level))
    elif kind == "lowres":
        small = zoom(img, (1, level, level), order=1)
        img = zoom(small, (1, img.shape[1] / small.shape[1], img.shape[2] / small.shape[2]), order=1)
    elif kind == "bias":
        lo = float(img.min())
        img = (img - lo) * _bias_field(img.shape, rng, level) + lo
    elif kind == "gamma":
        lo, hi = img.min(), img.max()
        img = ((img - lo) / (hi - lo + 1e-8)) ** level * (hi - lo) + lo
    else:
        raise ValueError(spec)
    return ((img - img.mean()) / (img.std() + 1e-8)).astype(np.float32)


def fig_crop(c, mean, std, path):
    """Three axial slices through the reference mask (or the prediction), stored small for figures."""
    lab = c["label"] > 0
    ref = lab if lab.any() else mean >= 0.5
    zs = np.where(ref.any(axis=(1, 2)))[0]
    zs = np.unique(np.quantile(zs, [0.25, 0.5, 0.75]).round().astype(int)) if len(zs) else np.array([lab.shape[0] // 2])
    np.savez_compressed(path, z=zs, image=c["image"][zs].astype(np.float16), label=c["label"][zs].astype(np.uint8),
                        mean=mean[zs].astype(np.float16), std=std[zs].astype(np.float16),
                        spacing=c["spacing"])


@torch.no_grad()
def predict(model, x, patch, device, flip=False):
    if flip:
        x = torch.flip(x, dims=[-1])
    logit = sliding_window(x, patch, model, overlap=0.5, batch=4)
    p = torch.softmax(logit.float(), 1)[:, 1]
    if flip:
        p = torch.flip(p, dims=[-1])
    return p[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True, help="fold directory created by train_seg.py")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--mc", type=int, default=8, help="number of MC-dropout samples")
    ap.add_argument("--roles", nargs="+", default=["cal", "test", "val"])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--save_maps", type=int, default=3, help="probability maps saved per role (figures)")
    ap.add_argument("--out_name", default="summaries.npz", help="e.g. summaries_mc16.npz for the MC ablation")
    ap.add_argument("--perturb", default=None, help="test-time image perturbation 'type:level' (see perturb())")
    ap.add_argument("--fig_dir", default=None, help="save 3-slice crops of every processed patient for figures")
    ap.add_argument("--mc_subsets", type=int, nargs="+", default=None,
                    help="run max(K) MC passes and write one summary file per K: <out_name stem>_mc<K>.npz")
    ap.add_argument("--prob_dir", default=None, help="save the mean probability map of every TEST patient (HD95)")
    ap.add_argument("--prob_k", type=int, default=8, help="number of MC samples behind the saved mean map")
    a = ap.parse_args()
    t0 = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_json(os.path.join(a.run, "split.json"))
    ck = torch.load(os.path.join(a.run, a.ckpt), map_location=device, weights_only=False)
    targs = ck["args"]
    patch = tuple(targs["patch"])
    model = build_model(targs["dropout"]).to(device)
    model.load_state_dict(ck["model"])
    hook = EmbeddingHook(model.bottleneck)

    cases = [c for c in load_cases(a.data) if split["roles"][c["name"]] in a.roles]
    if a.mc_subsets:
        a.mc = max(a.mc_subsets)
    subsets = a.mc_subsets or [a.mc]
    summaries, meta, embs = {k: [] for k in subsets}, [], []
    maps_dir = os.path.join(a.run, "maps")
    os.makedirs(maps_dir, exist_ok=True)
    n_saved = {}
    for i, c in enumerate(cases):
        role = split["roles"][c["name"]]
        if a.perturb:
            c = dict(c, image=perturb(c["image"], a.perturb, zlib.crc32((c["name"] + a.perturb).encode())))
        x = torch.from_numpy(c["image"])[None, None].to(device)
        model.eval()
        hook.active = True
        p_det = predict(model, x, patch, device)
        hook.active = False
        emb = hook.pop()
        samples = [p_det]
        if a.mc > 0:
            enable_mc_dropout(model)
            for k in range(a.mc):
                samples.append(predict(model, x, patch, device, flip=bool(k % 2)))
            model.eval()
        ps = np.stack(samples).astype(np.float32)
        vox_ml = float(np.prod(c["spacing"])) / 1000.0
        for k in subsets:
            summaries[k].append(summarize_case(ps[: 1 + k], c["label"], vox_ml, betas=a.betas, roi=c["roi"]))
        s = summaries[subsets[-1]][-1]
        if a.prob_dir and role == "test":
            os.makedirs(a.prob_dir, exist_ok=True)
            np.savez_compressed(os.path.join(a.prob_dir, c["name"] + ".npz"), mean=ps[: 1 + a.prob_k].mean(0).astype(np.float16),
                                label=c["label"].astype(np.uint8), roi=(np.ones_like(c["label"]) if c["roi"] is None else c["roi"]).astype(np.uint8), spacing=np.asarray(c["spacing"]))
        meta.append({"name": c["name"], "site": c["site"], "role": role,
                     "patient": c["patient"], "phase": c["phase"]})
        embs.append(emb)
        if n_saved.get(role, 0) < a.save_maps:
            n_saved[role] = n_saved.get(role, 0) + 1
            np.savez_compressed(os.path.join(maps_dir, c["name"] + ".npz"),
                                image=c["image"].astype(np.float16), label=c["label"],
                                mean=ps.mean(0).astype(np.float16), std=ps.std(0).astype(np.float16))
        if a.fig_dir:
            os.makedirs(a.fig_dir, exist_ok=True)
            fig_crop(c, ps.mean(0), ps.std(0), os.path.join(a.fig_dir, c["name"] + ".npz"))
        dice = 2 * ((ps.mean(0) >= 0.5) & (c["label"] > 0)).sum() / ((ps.mean(0) >= 0.5).sum() + c["label"].sum() + 1e-8)
        print(f"[{i + 1}/{len(cases)}] {c['name']:<20s} {role:<5s} dice@0.5={dice:.3f}  "
              f"vol={s['vol_true_ml']:.1f}ml  {(time.time() - t0) / 60:.1f} min", flush=True)

    for k in subsets:
        out = stack_summaries(summaries[k], meta)
        out["emb"] = np.stack(embs)
        out["target_site"] = np.array(split["target_site"])
        out["perturb"] = np.array(a.perturb or "none")
        out["mc"] = np.array(k)
        name = a.out_name if not a.mc_subsets else a.out_name.replace(".npz", f"_mc{k}.npz")
        np.savez_compressed(os.path.join(a.run, name), **out)
        print("saved", os.path.join(a.run, name))


if __name__ == "__main__":
    main()
