"""
ir2_qualitative.py
==================
IR2 qualitative panels.

The decisive comparison is IR2 vs IR1B1_E100 on the SAME cell, because the whole point of
IR2 is to remove a failure that was only visible in images. Panels therefore render both
models side by side, and the cases include the exact cells where E100 failed.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd


def qualitative_ir2(rd, CFG, D, DEVICE, project, ir1_run, test_split, max_cases=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from ldm.models.diffusion import fidelity_runtime as FR
    import image_residual as IR
    import nonuniform_method_adapter as A
    import ir1_corrected_inference as CI
    import ir1_audit_common as AC
    import ir2_components as C
    from skimage.metrics import structural_similarity as sk

    def subj(p): return os.path.basename(os.path.dirname(p))
    lines = [l.strip() for l in open(test_split) if l.strip()]
    path_of = {subj(os.path.join(project, v)): os.path.join(project, v) for v in lines}
    fs = json.load(open(os.path.join(ir1_run, "validation_matrix.json")))["family_seed"]

    def load(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEVICE)
        m.load_state_dict(ck["state_dict"]); m.eval()
        return m, ck

    m_ir2, ck2 = load(os.path.join(rd, "checkpoints", "best_ir2.pt"))
    e100_ck = os.path.join(project, str(CFG.e100_run), "checkpoints", "best_constrained.pt")
    m_e100 = load(e100_ck)[0] if os.path.exists(e100_ck) else None

    s0 = sorted(path_of.keys())[0]
    cases = [("U4 burst at R=16 -- E100's catastrophic failure mode", s0, 16, "U4"),
             ("Severe undersampling R=16 uniform", s0, 16, "U0"),
             ("Typical regime R=4 uniform", s0, 4, "U0"),
             ("Dense sampling R=2 uniform", s0, 2, "U0"),
             ("U3 irregular at R=16", s0, 16, "U3")]
    pl = os.path.join(rd, "paired_ir2_vs_linear.csv")
    if os.path.exists(pl):
        d = pd.read_csv(pl)
        r = d.sort_values("delta_psnr").iloc[0]
        cases.append((f"Worst PSNR cell vs linear ({r.delta_psnr:+.2f} dB)",
                      r.subject, int(r.nominal_R), r.mask_family))
        r = d.sort_values("delta_ssim").iloc[0]
        cases.append((f"Worst SSIM cell vs linear ({r.delta_ssim:+.4f})",
                      r.subject, int(r.nominal_R), r.mask_family))

    outdir = os.path.join(rd, "qualitative")
    os.makedirs(outdir, exist_ok=True)
    idx, seen = [], set()
    for label, s, R, fam in cases:
        if len(idx) >= max_cases:
            break
        if (s, R, fam) in seen or s not in path_of:
            continue
        seen.add((s, R, fam))
        prep = FR.prepare_volumes([path_of[s]], CFG.p_lo, CFG.p_hi, D)[0]
        gt = prep["vol01"].astype(np.float32)
        ret = (IR.masks.uniform_mask(D, R) if fam == "U0"
               else IR.masks.nonuniform_mask(D, R, fam, int(fs[fam])))
        miss = IR.masks.missing_of(ret, D)
        x2, x_lin, d2, _ = C.reconstruct_ir2(m_ir2, gt, ret, D, DEVICE)
        xe = CI.reconstruct_volume_direct(m_e100, gt, ret, D, DEVICE)[0] if m_e100 else None
        x_cub = A.interpolate_nu(prep, ret, "cubic")[0]
        x_sp = IR.inputs.sparse_volume(gt, ret, D)
        prof = IR.masks.positional_profiles(ret, D); gaps = prof["local_gap"]
        cand = [z for z in miss if (gt[:, :, z] > 0).sum() > 3000]
        if not cand:
            continue
        z = max(cand, key=lambda k: (gaps[k], (gt[:, :, k] > 0).sum()))
        g2 = gt[:, :, z]
        bg = g2 <= 0.0

        def stat(v):
            a = v[:, :, z].astype(np.float32)
            m = g2 > 0
            ps = float(10 * np.log10(1.0 / (((a - g2) ** 2)[m].mean() + 1e-12)))
            ss = float(sk(g2, a, data_range=1.0))
            hz = float(a[bg].mean()) if bg.sum() else float("nan")
            return ps, ss, hz
        st = {"linear": stat(x_lin), "cubic": stat(x_cub), "IR2": stat(x2)}
        if xe is not None:
            st["E100"] = stat(xe)

        panels = [("ground truth", g2, "gray", (0, 1)),
                  ("sparse input", x_sp[:, :, z], "gray", (0, 1)),
                  ("linear", x_lin[:, :, z], "gray", (0, 1)),
                  ("cubic", x_cub[:, :, z], "gray", (0, 1))]
        if xe is not None:
            panels.append(("IR1B1_E100 (old)", xe[:, :, z], "gray", (0, 1)))
        panels += [("IR2 (new)", x2[:, :, z], "gray", (0, 1)),
                   ("|err| linear", np.abs(x_lin[:, :, z] - g2), "inferno", (0, 0.3))]
        if xe is not None:
            panels.append(("|err| E100", np.abs(xe[:, :, z] - g2), "inferno", (0, 0.3)))
        panels += [("|err| IR2", np.abs(x2[:, :, z] - g2), "inferno", (0, 0.3)),
                   ("IR2 delta", d2[:, :, z], "coolwarm", (-0.3, 0.3)),
                   ("edges GT", AC.grad_mag(g2), "magma", (0, 0.5)),
                   ("edges IR2", AC.grad_mag(x2[:, :, z]), "magma", (0, 0.5))]
        if xe is not None:
            panels.append(("BACKGROUND E100", np.where(bg, xe[:, :, z], np.nan), "hot", (0, 0.3)))
        panels.append(("BACKGROUND IR2", np.where(bg, x2[:, :, z], np.nan), "hot", (0, 0.3)))

        ncol = 6
        nrow = int(np.ceil(len(panels) / ncol))
        fig, ax = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.8 * nrow))
        ax = np.atleast_2d(ax)
        for i, (t, im, cm, (lo, hi)) in enumerate(panels):
            a = ax[i // ncol, i % ncol]
            a.imshow(np.asarray(im).T, cmap=cm, vmin=lo, vmax=hi)
            a.set_title(t, fontsize=8); a.axis("off")
        for i in range(len(panels), nrow * ncol):
            ax[i // ncol, i % ncol].axis("off")
        line = "  ".join(f"{k}: {v[0]:.2f}dB/{v[1]:.3f}/haze {v[2]:.4f}" for k, v in st.items())
        fig.suptitle(f"{label}\n{s}  R={R}  {fam}  z={z}  (gap {int(gaps[z])})  "
                     f"| IR2 epoch {int(ck2.get('epoch',-1))}\n{line}", fontsize=9)
        fig.tight_layout()
        fn = f"panel_{s}_R{R}_{fam}_z{z}.png"
        fig.savefig(os.path.join(outdir, fn), dpi=115)
        plt.close(fig)
        rec = dict(label=label, subject=s, nominal_R=R, mask_family=fam, z=int(z),
                   local_gap=int(gaps[z]), file=fn)
        for k, v in st.items():
            rec[f"psnr_{k}"], rec[f"ssim_{k}"], rec[f"haze_{k}"] = v
        idx.append(rec)
        print(f"[qual] {label}: {fn}  ({line})", flush=True)
        del prep
    pd.DataFrame(idx).to_csv(os.path.join(rd, "qualitative_index.csv"), index=False)
    return pd.DataFrame(idx)
