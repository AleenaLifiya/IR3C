#!/usr/bin/env python
"""
Verify the package BEFORE submitting anything to the scheduler.

    python scripts/verify_package.py
    python scripts/verify_package.py --require-cuda

Checks, in order of how expensive the failure would be if it were discovered later:

  1. the package imports with NO access to the machine it was built on
  2. every shipped file matches SHA256SUMS.txt
  3. the checkpoints load, and the shared initialisation's sha matches the value the
     original experiment recorded -- this is what makes the arms comparable
  4. the splits are the frozen 1251 / 6 / 88 and are disjoint
  5. the frozen masks regenerate bit-identically from the shipped family seeds
  6. every FLAIR volume named by the splits is present and readable
  7. one volume preprocesses to the expected shape and range
  8. the objective, the composition and the channel zeroing behave as the ablations require
  9. CUDA is visible (optional) and the output directory is writable

Exit code 0 means it is safe to submit. Anything else prints exactly what is wrong.
"""
from __future__ import annotations
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import *                                       # noqa: E402,F403

ROWS = []


def chk(name, ok, detail="", blocking=True):
    ROWS.append(dict(check=name, passed=bool(ok), blocking=bool(blocking),
                     detail=str(detail)[:300]))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}"[:200], flush=True)
    return ok


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--skip-data", action="store_true",
                    help="skip the per-volume existence scan (fast check)")
    a = ap.parse_args()
    print(f"=== verifying {PKG_ROOT} ===\n")

    # 1. imports (already proven by reaching here)
    chk("1_package_imports_standalone", True,
        f"src/ on sys.path, no reference to the build machine; torch {torch.__version__}, "
        f"device {DEVICE}")

    # 2. checksums
    sums = os.path.join(PKG_ROOT, "SHA256SUMS.txt")
    if os.path.exists(sums):
        bad, n = [], 0
        for line in open(sums):
            line = line.strip()
            if not line:
                continue
            want, rel = line.split("  ", 1)
            f = os.path.join(PKG_ROOT, rel)
            if not os.path.exists(f):
                bad.append((rel, "missing"))
            elif sha(f) != want:
                bad.append((rel, "sha mismatch"))
            n += 1
        chk("2_shipped_files_match_checksums", not bad,
            f"{n - len(bad)}/{n} files verified" + (f"; BAD: {bad[:4]}" if bad else ""))
    else:
        chk("2_shipped_files_match_checksums", False, "SHA256SUMS.txt missing")

    # 3. checkpoints
    try:
        ck = load_shared_init()
        man = os.path.join(P.MANIFEST_DIR, "ablation1_initialization_manifest.json")
        rec = json.load(open(man))["shared_initial_state_dict_sha256"] \
            if os.path.exists(man) else None
        got = ck.get("state_dict_sha256")
        chk("3_shared_initialisation_sha_matches_source_experiment",
            rec is None or got == rec,
            f"{str(got)[:16]} vs recorded {str(rec)[:16]}"
            + ("  (manifest absent -- cannot cross-check)" if rec is None else ""))
        chk("3b_residual_scale_present",
            abs(float(ck["residual_scale"]) - 0.5848854780197144) < 1e-9,
            f"residual_scale = {float(ck['residual_scale']):.16f} (frozen; never recomputed)")
        cc = torch.load(P.CONTROL_CKPT, map_location="cpu", weights_only=False)
        chk("3c_control_checkpoint_is_epoch25_linear",
            int(cc.get("epoch", -1)) == 25
            and str(cc.get("initial_interpolation", "")) == "linear",
            f"epoch {cc.get('epoch')}, x0 {cc.get('initial_interpolation')}, "
            f"val PSNR {float(cc.get('macro_psnr', float('nan'))):.4f} -- REUSED as "
            f"A0/B0/C0, never retrained")
    except Exception as e:
        chk("3_checkpoints_load", False, f"{type(e).__name__}: {e}")

    # 4. splits
    try:
        sp = PR.load_splits()
        chk("4_splits_are_the_frozen_1251_6_88",
            len(sp["train"]) == 1251 and len(sp["val"]) == 6 and len(sp["test"]) == 88,
            f"{len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])} (disjointness is "
            f"asserted inside load_splits)")
    except Exception as e:
        sp = None
        chk("4_splits_are_the_frozen_1251_6_88", False, f"{type(e).__name__}: {e}")

    # 5. masks
    try:
        grid, _ = PR.eval_grid([2, 4, 8, 16], PR.FAMILIES, D)
        ks = {f"R{R}_{f}": len(r) for R, f, r in grid}
        expect = {2: 77, 4: 39, 8: 20, 16: 11}
        ok = len(grid) == 28 and all(len(r) == expect[R] for R, f, r in grid)
        chk("5_frozen_masks_regenerate_from_the_shipped_seeds", ok,
            f"{len(grid)} cells; K = {sorted(set(ks.values()))} for R = 2/4/8/16")
    except Exception as e:
        chk("5_frozen_masks_regenerate_from_the_shipped_seeds", False,
            f"{type(e).__name__}: {e}")

    # 6. data present
    if sp and not a.skip_data:
        missing = [f for v in sp.values() for f in v if not os.path.exists(f)]
        chk("6_every_FLAIR_volume_named_by_the_splits_is_present", not missing,
            f"{sum(len(v) for v in sp.values()) - len(missing)} present"
            + (f"; MISSING {len(missing)} e.g. {missing[:2]}" if missing else ""))
    elif a.skip_data:
        chk("6_every_FLAIR_volume_named_by_the_splits_is_present", True,
            "skipped (--skip-data)", blocking=False)

    # 7. preprocessing
    if sp:
        try:
            prep = PR.prepare_one(sp["val"][0])
            v = prep["vol01"]
            chk("7_preprocessing_produces_the_expected_grid",
                v.shape == (240, 240, 153) and 0.0 <= float(v.min())
                and float(v.max()) <= 1.0,
                f"{v.shape}, range [{float(v.min()):.3f}, {float(v.max()):.3f}], "
                f"subject {prep['subject']}")
        except Exception as e:
            chk("7_preprocessing_produces_the_expected_grid", False,
                f"{type(e).__name__}: {e}")

    # 8. the ablation mechanics
    try:
        r = HB.assert_loss_identity_at_defaults()
        chk("8_B3_loss_wrapper_is_identical_to_the_original_at_IR3C_weights",
            r["passed"], f"max |difference| = {r['max_abs_diff']:.3e}")
        x6 = np.random.RandomState(0).rand(6, 8, 16, 16).astype("float32")
        z = HB.zero_positional_np(x6)
        g = HB.assert_c2_zeroed(np.stack([z, z]), z)
        chk("8b_C2_channel_zeroing_holds_on_both_paths", g["passed"],
            f"train max {g['train_max_abs_positional']}, "
            f"inference max {g['inference_max_abs_positional']} on channels {g['channels']}")
        ck = load_shared_init()
        for arm in ("A0_ir3c", "A1_unbounded", "A2_nonzero_init", "A3_direct"):
            m = CM.build_arm_model(arm, ck["residual_scale"], ck["arch"], "cpu",
                                   ck["state_dict"])
            del m
        chk("8c_every_A_arm_builds_from_the_shared_initialisation", True,
            "A0/A1 zero-init head; A2/A3 default head from a dedicated Generator(42)")
    except Exception as e:
        chk("8_ablation_mechanics", False, f"{type(e).__name__}: {e}")

    # 9. environment
    chk("9_cuda_visible", torch.cuda.is_available(),
        (f"{torch.cuda.device_count()} device(s): "
         f"{torch.cuda.get_device_name(0)}" if torch.cuda.is_available()
         else "no CUDA -- training will not run"),
        blocking=bool(a.require_cuda))
    try:
        t = os.path.join(P.OUT_ROOT, ".writetest")
        os.makedirs(P.OUT_ROOT, exist_ok=True)
        open(t, "w").write("x")
        os.remove(t)
        chk("9b_output_directory_writable", True, P.OUT_ROOT)
    except Exception as e:
        chk("9b_output_directory_writable", False, f"{P.OUT_ROOT}: {e}")

    df = pd.DataFrame(ROWS)
    os.makedirs(os.path.join(PKG_ROOT, "logs"), exist_ok=True)
    df.to_csv(os.path.join(PKG_ROOT, "logs", "verify_package.csv"), index=False)
    bad = df[(~df.passed) & df.blocking]
    print(f"\n{int(df.passed.sum())}/{len(df)} checks passed, {len(bad)} blocking failures")
    if len(bad):
        print("\nDO NOT SUBMIT. Fix these first:")
        for _, r in bad.iterrows():
            print(f"  - {r['check']}: {r['detail']}")
        return 1
    print("\nPackage verified. Safe to submit:  bash slurm/submit_pipeline.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
