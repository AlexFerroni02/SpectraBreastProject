"""
Dedicated Zero-Leakage Leave-One-Mouse-Out (LOMO) evaluation suite answering all
4 biological research questions on the Osteopetrosis murine bone Raman dataset
(`dataset_renzo_fr_1000.npz`) using pre-trained `Barlow Twins` (or `SMAE-FP`)
vs `Scratch` baselines + Integrated Gradients XAI:

- Q1 (14 days, all bones): 3-class genotype discrimination (`WT` vs `Rankl ko` vs `oc/oc`, 13 mice)
- Q2 (14 days, bone comparison): `long bone` (femur+tibia, 13 mice) vs `skull` (11 mice)
- Q3 (18 days, skull): HSCT bone transplantation efficacy (`oc/oc` vs `HSCT`, 7 mice;
  and 3-class `WT` vs `oc/oc` vs `HSCT`, 10 mice + SSL embedding recovery trajectory)
- Q4 (WT 7 -> 35 days): Healthy bone maturation age-regression curve (24 WT mice, LOMO)
  and projection of `oc/oc`, `Rankl ko`, and `HSCT` onto the WT biological-age curve.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from spectrabreast.training.finetune import (
    _aggregate_subject_metrics,
    _build_classifier,
    _evaluate_loader,
    _set_seed,
    _train_single_fold,
)
from spectrabreast.training.finetune_plotting import (
    compute_integrated_gradients,
    plot_integrated_gradients_profiles,
)
from spectrabreast.training.plotting import save_experiment_notebook


def _compute_oof_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    mouse_ids: np.ndarray,
) -> dict[str, float]:
    n_classes = y_prob.shape[1]
    try:
        auc = float(
            roc_auc_score(y_true, y_prob[:, 1])
            if n_classes == 2
            else roc_auc_score(y_true, y_prob, multi_class="ovr")
        )
    except ValueError:
        auc = float("nan")
    res = {
        "spec_accuracy": float(accuracy_score(y_true, y_pred)),
        "spec_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "spec_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "spec_roc_auc": auc,
    }
    subj = _aggregate_subject_metrics(y_true, y_prob, mouse_ids)
    res.update(subj)
    return res


def _run_lomo_classification(
    task_name: str,
    X: np.ndarray,
    y: np.ndarray,
    mice: np.ndarray,
    class_names: list[str],
    wavenumbers: np.ndarray,
    model_type: str,
    model_cfg: dict[str, Any],
    ckpt_path: Path,
    t_cfg: dict[str, Any],
    device: torch.device,
    run_scratch: bool = True,
    run_ig: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict Leave-One-Mouse-Out (LOMO) evaluation with internal mouse-grouped validation."""
    uniq_mice = np.unique(mice)
    n_classes = len(class_names)
    modes = ["pretrained_lpft", "scratch"] if run_scratch else ["pretrained_lpft"]
    out: dict[str, Any] = {"task": task_name, "n_spectra": int(len(y)), "n_mice": int(len(uniq_mice)), "modes": {}}

    print(f"\n{'='*72}\n[{task_name}] N={len(y)} spectra | {len(uniq_mice)} mice | Classes={class_names}\n{'='*72}", flush=True)

    ig_model: nn.Module | None = None
    ig_best_loss = float("inf")

    for mode in modes:
        is_pre = mode == "pretrained_lpft"
        t0 = time.time()
        oof_true, oof_pred, oof_prob, oof_mice = [], [], [], []

        for m_idx, test_mouse in enumerate(uniq_mice):
            _set_seed(seed + m_idx)
            te_m = mice == test_mouse
            tr_m = ~te_m
            X_tr_full, y_tr_full, g_tr_full = X[tr_m], y[tr_m], mice[tr_m]
            X_te, y_te = X[te_m], y[te_m]

            # Build internal mouse-grouped validation split without ever touching test_mouse
            min_mice_per_cls = min(len(np.unique(g_tr_full[y_tr_full == c])) for c in range(n_classes))
            n_val_splits = max(2, min(3, min_mice_per_cls))
            sgkf = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=seed + m_idx)
            tr_i, va_i = next(sgkf.split(X_tr_full, y_tr_full, groups=g_tr_full))

            model = _build_classifier(
                model_type=model_type,
                model_cfg=model_cfg,
                num_classes=n_classes,
                checkpoint_path=ckpt_path if is_pre else None,
                device=device,
            )
            model, hist_df, _ = _train_single_fold(
                model=model,
                model_type=model_type,
                X_tr=X_tr_full[tr_i],
                y_tr=y_tr_full[tr_i],
                X_va=X_tr_full[va_i],
                y_va=y_tr_full[va_i],
                t_cfg=t_cfg,
                is_pretrained=is_pre,
                device=device,
            )

            te_loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float32)),
                    torch.from_numpy(np.ascontiguousarray(y_te, dtype=np.int64)),
                ),
                batch_size=128,
                shuffle=False,
            )
            te_m_dict = _evaluate_loader(model, te_loader, nn.CrossEntropyLoss(), device)
            oof_true.append(te_m_dict["y_true"])
            oof_pred.append(te_m_dict["y_pred"])
            oof_prob.append(te_m_dict["y_prob"])
            oof_mice.append(mice[te_m])

            if is_pre and run_ig:
                min_vl = float(hist_df["val_loss"].min()) if not hist_df.empty else float("inf")
                if min_vl < ig_best_loss:
                    ig_best_loss = min_vl
                    ig_model = copy.deepcopy(model)

        y_t = np.concatenate(oof_true)
        y_p = np.concatenate(oof_pred)
        y_pr = np.concatenate(oof_prob)
        m_all = np.concatenate(oof_mice)
        metrics = _compute_oof_metrics(y_t, y_p, y_pr, m_all)
        elapsed = time.time() - t0
        metrics["elapsed_sec"] = round(elapsed, 1)

        out["modes"][mode] = {
            "metrics": metrics,
            "y_true": y_t,
            "y_pred": y_p,
            "y_prob": y_pr,
            "mice": m_all,
        }
        print(
            f"  [{task_name} | {mode:15s}] Spec Acc={metrics['spec_accuracy']*100:.2f}% "
            f"BalAcc={metrics['spec_balanced_accuracy']*100:.2f}% F1={metrics['spec_macro_f1']*100:.2f}% "
            f"AUC={metrics['spec_roc_auc']*100:.2f}% | "
            f"Mouse Acc={metrics.get('subject_accuracy', float('nan'))*100:.2f}% "
            f"Mouse F1={metrics.get('subject_macro_f1', float('nan'))*100:.2f}% | {elapsed:.1f}s",
            flush=True,
        )

    if run_ig and ig_model is not None:
        ig_profiles, peaks_df = compute_integrated_gradients(
            model=ig_model,
            X_np=X,
            y_np=y,
            wavenumbers=wavenumbers,
            class_names=class_names,
            device=device,
            steps=40,
            max_samples_per_class=80,
        )
        out["ig_profiles"] = ig_profiles
        out["peaks_df"] = peaks_df

    return out


@torch.no_grad()
def _extract_ssl_embeddings(
    X: np.ndarray,
    model_type: str,
    model_cfg: dict[str, Any],
    ckpt_path: Path,
    device: torch.device,
) -> np.ndarray:
    clf = _build_classifier(
        model_type=model_type,
        model_cfg=model_cfg,
        num_classes=2,
        checkpoint_path=ckpt_path,
        device=device,
    )
    clf.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))),
        batch_size=128,
        shuffle=False,
    )
    feats = []
    for (xb,) in loader:
        xb = xb.to(device)
        if model_type == "smae":
            h = clf.encoder.encode_features(xb, pool="mean")
        else:
            h = clf.encoder(xb)
        feats.append(h.cpu().numpy())
    return np.vstack(feats)


def _run_q4_wt_development(
    X_all: np.ndarray,
    pathology: np.ndarray,
    age_num: np.ndarray,
    mice: np.ndarray,
    bone_type: np.ndarray,
    model_type: str,
    model_cfg: dict[str, Any],
    ckpt_path: Path,
    device: torch.device,
    fig_dir: Path,
    out_dir: Path,
) -> tuple[dict[str, float], Path]:
    """Q4: WT bone maturation age trajectory (7 -> 35 days) using frozen SSL embeddings."""
    print(f"\n{'='*72}\n[Q4: WT Bone Development Reference Curve (7 -> 35 days)]\n{'='*72}", flush=True)
    emb_all = _extract_ssl_embeddings(X_all, model_type, model_cfg, ckpt_path, device)

    wt_m = pathology == "WT"
    E_wt, a_wt, m_wt = emb_all[wt_m], age_num[wt_m], mice[wt_m]
    uniq_wt_mice = np.unique(m_wt)

    # Strict LOMO regression on the 24 WT mice
    oof_true, oof_pred, oof_mice = [], [], []
    alphas = np.logspace(-1, 5, 25)
    for test_mouse in uniq_wt_mice:
        te = m_wt == test_mouse
        tr = ~te
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        reg.fit(E_wt[tr], a_wt[tr])
        preds = reg.predict(E_wt[te])
        oof_true.append(a_wt[te])
        oof_pred.append(preds)
        oof_mice.append(m_wt[te])

    yt = np.concatenate(oof_true)
    yp = np.concatenate(oof_pred)
    ym = np.concatenate(oof_mice)

    # Mouse-level WT predictions
    wt_mouse_true, wt_mouse_pred = [], []
    for mu in uniq_wt_mice:
        mask = ym == mu
        wt_mouse_true.append(float(yt[mask].mean()))
        wt_mouse_pred.append(float(yp[mask].mean()))

    q4_metrics = {
        "wt_lomo_spec_r2": float(r2_score(yt, yp)),
        "wt_lomo_spec_mae_days": float(mean_absolute_error(yt, yp)),
        "wt_lomo_mouse_r2": float(r2_score(wt_mouse_true, wt_mouse_pred)),
        "wt_lomo_mouse_mae_days": float(mean_absolute_error(wt_mouse_true, wt_mouse_pred)),
    }
    print(
        f"  [Q4 WT LOMO] Spec R²={q4_metrics['wt_lomo_spec_r2']:.3f} (MAE={q4_metrics['wt_lomo_spec_mae_days']:.2f} d) | "
        f"Mouse R²={q4_metrics['wt_lomo_mouse_r2']:.3f} (MAE={q4_metrics['wt_lomo_mouse_mae_days']:.2f} d)",
        flush=True,
    )

    # Fit full WT reference curve and project diseased/treated mice onto biological bone age
    full_wt_reg = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    full_wt_reg.fit(E_wt, a_wt)
    pred_bio_age = full_wt_reg.predict(emb_all)
    # Replace WT entries with their strict LOMO out-of-fold predictions for fair plotting!
    wt_oof_map = {mu: pr for mu, pr in zip(uniq_wt_mice, wt_mouse_pred)}

    proj_rows = []
    for mu in np.unique(mice):
        m = mice == mu
        pat = str(pathology[m][0])
        true_a = float(age_num[m][0])
        pred_a = wt_oof_map[mu] if pat == "WT" else float(pred_bio_age[m].mean())
        proj_rows.append({
            "mouse_id": str(mu),
            "pathology": pat,
            "chronological_age_days": true_a,
            "predicted_wt_bone_age_days": round(pred_a, 2),
            "age_gap_days": round(pred_a - true_a, 2),
        })
    proj_df = pd.DataFrame(proj_rows)
    proj_df.to_csv(out_dir / "q4_biological_bone_age_projection.csv", index=False)

    # Plot Q4 figure: Left = WT trajectory + diseased projections; Right = 18-day PCA recovery
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    palette = {"WT": "#007C8C", "Rankl ko": "#D97706", "oc/oc": "#C81D77", "HSCT": "#16A34A"}
    markers = {"WT": "o", "Rankl ko": "s", "oc/oc": "^", "HSCT": "D"}

    ax1.plot([5, 37], [5, 37], linestyle="--", color="#64748B", lw=1.3, label="Ideal WT Reference (y = x)")
    for pat in ["WT", "Rankl ko", "oc/oc", "HSCT"]:
        sub = proj_df[proj_df["pathology"] == pat]
        if sub.empty:
            continue
        jitter = {"WT": -0.35, "Rankl ko": 0.0, "oc/oc": 0.35, "HSCT": 0.70}[pat]
        ax1.scatter(
            sub["chronological_age_days"] + jitter,
            sub["predicted_wt_bone_age_days"],
            c=palette[pat], marker=markers[pat], s=78, alpha=0.90, edgecolors="white", lw=0.7,
            label=f"{pat} (n={len(sub)} mice)",
        )
    ax1.set_title(
        f"Q4: WT Bone Development Curve (LOMO Mouse R²={q4_metrics['wt_lomo_mouse_r2']:.2f}, "
        f"MAE={q4_metrics['wt_lomo_mouse_mae_days']:.1f}d)\n& Diseased/HSCT Projection",
        fontsize=10.5, fontweight="bold",
    )
    ax1.set_xlabel("Chronological Age (days)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Predicted WT-Reference Bone Age (days)", fontsize=9.8, fontweight="bold")
    ax1.set_xlim(4, 38)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: 18-day SSL Embedding PCA (WT vs oc/oc vs HSCT)
    m18 = age_num == 18
    E18 = StandardScaler().fit_transform(emb_all[m18])
    Z18 = PCA(n_components=2, random_state=42).fit_transform(E18)
    pat18, mice18 = pathology[m18], mice[m18]
    for pat in ["WT", "oc/oc", "HSCT"]:
        pm = pat18 == pat
        ax2.scatter(Z18[pm, 0], Z18[pm, 1], c=palette[pat], alpha=0.28, s=20)
        for mu in np.unique(mice18[pm]):
            mm = pm & (mice18 == mu)
            cx, cy = float(Z18[mm, 0].mean()), float(Z18[mm, 1].mean())
            ax2.scatter(cx, cy, c=palette[pat], marker=markers[pat], s=110, edgecolors="black", lw=0.9)
            ax2.annotate(str(mu), (cx, cy), xytext=(4, 4), textcoords="offset points", fontsize=7.8, fontweight="bold")
        ax2.scatter([], [], c=palette[pat], marker=markers[pat], s=80, edgecolors="black", label=f"{pat} mouse centroid")
    ax2.set_title("Q3 Visual Audit: Frozen SSL Embedding PCA at 18 Days\n(Skull: WT vs. oc/oc vs. HSCT Transplanted)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("SSL Feature PC1", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("SSL Feature PC2", fontsize=9.8, fontweight="bold")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    p_q4 = fig_dir / "fig_q4_wt_development_and_q3_pca.png"
    fig.savefig(p_q4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return q4_metrics, p_q4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full LOMO evaluation for Renzo Vanna's 4 osteopetrosis questions.")
    parser.add_argument("--model-type", type=str, default="barlow_twins", choices=["barlow_twins", "smae"])
    parser.add_argument("--regime", type=str, default="FR", choices=["FR", "FP", "CH"])
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="experiments/bt_exp1_resnet34_bs512/last_checkpoint.pth",
        help="Path to pre-trained checkpoint relative to repo root.",
    )
    parser.add_argument("--out-dir", type=str, default="experiments/renzo_study_bt_ep200")
    parser.add_argument("--no-scratch", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ckpt_path = root / args.checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = root / args.out_dir
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RenzoStudy] Device={device} | Model={args.model_type} | Regime={args.regime} | Ckpt={ckpt_path}", flush=True)

    # Load dataset_renzo with all original biological metadata
    d = np.load(root / "data/02_ready/downstream/FR/dataset_renzo_fr_1000.npz", allow_pickle=True)
    if args.regime == "FP":
        X_all, wn = d["spectra_fp"].astype(np.float32), d["wavenumbers_fp"].astype(np.float32)
    elif args.regime == "CH":
        X_all, wn = d["spectra_ch"].astype(np.float32), d["wavenumbers_ch"].astype(np.float32)
    else:
        X_all, wn = d["spectra"].astype(np.float32), d["wavenumbers"].astype(np.float32)

    mice = np.asarray([str(x) for x in d["sample_id"]])
    bone_type = np.asarray([str(x) for x in d["bone_type"]])
    pathology = np.asarray([str(x) for x in d["pathology"]])
    age_num = np.asarray([int(str(x)) for x in d["age"]], dtype=np.int32)

    model_cfg: dict[str, Any] = (
        {"backbone": "resnet34", "seq_len": 1000, "pool_mode": "avgpool2_flatten", "head_hidden_dim": 256, "head_dropout": 0.45}
        if args.model_type == "barlow_twins"
        else {"spectrum_size": 1000, "patch_size": 100, "embed_dim": 256, "depth": 8, "num_heads": 8, "mlp_dim": 512, "head_hidden_dim": 128, "head_dropout": 0.35}
    )
    t_cfg: dict[str, Any] = {
        "batch_size": 32,
        "lp_epochs": 20,
        "lp_lr": 5e-4,
        "ft_epochs": 55,
        "ft_lr": 2e-5 if args.model_type == "barlow_twins" else 1e-5,
        "scratch_epochs": 65,
        "scratch_lr": 1e-4,
        "freeze_bn": (args.model_type == "barlow_twins"),
        "weight_decay": 1e-4,
        "early_stopping_patience": 15,
        "use_augment": True,
        "aug_max_shift": 3,
        "aug_max_mask": 40,
        "aug_noise_std": 0.002,
    }
    cfg_record = {
        "experiment_name": out_dir.name,
        "seed": args.seed,
        "data": {"benchmark": "dataset_renzo_questions", "regime": args.regime},
        "model": {"type": args.model_type, "pretrained_checkpoint": args.checkpoint, **model_cfg},
        "training": t_cfg,
    }
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg_record, sort_keys=False), encoding="utf-8")

    # Define Q1, Q2a, Q2b, Q3a, Q3b
    def _encode_labels(pat_arr: np.ndarray, names: list[str]) -> np.ndarray:
        lut = {n: i for i, n in enumerate(names)}
        return np.asarray([lut[p] for p in pat_arr], dtype=np.int64)

    m_14_3c = (age_num == 14) & np.isin(pathology, ["WT", "Rankl ko", "oc/oc"])
    m_14_lb = m_14_3c & (bone_type == "long bone")
    m_14_sk = m_14_3c & (bone_type == "skull")
    m_18_bin = (age_num == 18) & np.isin(pathology, ["oc/oc", "HSCT"])
    m_18_3c = (age_num == 18) & np.isin(pathology, ["WT", "oc/oc", "HSCT"])

    task_specs = [
        ("Q1_14d_AllBones_3Genotypes", m_14_3c, ["WT", "Rankl ko", "oc/oc"], True),
        ("Q2a_14d_LongBone_3Genotypes", m_14_lb, ["WT", "Rankl ko", "oc/oc"], True),
        ("Q2b_14d_Skull_3Genotypes", m_14_sk, ["WT", "Rankl ko", "oc/oc"], True),
        ("Q3a_18d_HSCT_vs_ococ", m_18_bin, ["oc/oc", "HSCT"], True),
        ("Q3b_18d_WT_ococ_HSCT", m_18_3c, ["WT", "oc/oc", "HSCT"], False),
    ]

    task_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    saved_figs: list[Path] = []

    for t_name, mask, c_names, do_ig in task_specs:
        res = _run_lomo_classification(
            task_name=t_name,
            X=X_all[mask],
            y=_encode_labels(pathology[mask], c_names),
            mice=mice[mask],
            class_names=c_names,
            wavenumbers=wn,
            model_type=args.model_type,
            model_cfg=model_cfg,
            ckpt_path=ckpt_path,
            t_cfg=t_cfg,
            device=device,
            run_scratch=(not args.no_scratch),
            run_ig=do_ig,
            seed=args.seed,
        )
        task_results[t_name] = res
        for mode, m_obj in res["modes"].items():
            mm = m_obj["metrics"]
            summary_rows.append({
                "task": t_name,
                "mode": mode,
                "n_mice": res["n_mice"],
                "n_spectra": res["n_spectra"],
                "spec_acc": round(mm["spec_accuracy"] * 100, 2),
                "spec_bal_acc": round(mm["spec_balanced_accuracy"] * 100, 2),
                "spec_macro_f1": round(mm["spec_macro_f1"] * 100, 2),
                "spec_auc": round(mm["spec_roc_auc"] * 100, 2),
                "mouse_acc": round(mm.get("subject_accuracy", float("nan")) * 100, 2),
                "mouse_macro_f1": round(mm.get("subject_macro_f1", float("nan")) * 100, 2),
            })

        if do_ig and "ig_profiles" in res:
            res["peaks_df"].to_csv(out_dir / f"top_peaks_ig_{t_name}.csv", index=False)
            p_ig = fig_dir / f"fig_ig_{t_name}.png"
            plot_integrated_gradients_profiles(
                wavenumbers=wn,
                X_test=X_all[mask],
                y_test=_encode_labels(pathology[mask], c_names),
                ig_profiles=res["ig_profiles"],
                class_names=c_names,
                out_path=p_ig,
            )
            plt.close("all")
            saved_figs.append(p_ig)

    # Summary Figure 1: Q1–Q3 Overview Bar Chart (Pre-Trained vs Scratch + Long Bone vs Skull)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "renzo_lomo_summary.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4))
    tasks_order = [s[0] for s in task_specs]
    short_lbls = ["Q1: 14d\nAll Bones", "Q2a: 14d\nLong Bone", "Q2b: 14d\nSkull", "Q3a: 18d\nHSCT vs oc/oc", "Q3b: 18d\nWT/oc/HSCT"]
    x = np.arange(len(tasks_order))
    w = 0.36
    for idx, (mode, col, lbl) in enumerate([("scratch", "#94A3B8", "Scratch"), ("pretrained_lpft", "#007C8C", f"Pre-Trained {args.model_type.upper()}")]):
        sub = summary_df[summary_df["mode"] == mode].set_index("task")
        if sub.empty:
            continue
        vals_f1 = [float(sub.loc[t, "spec_macro_f1"]) for t in tasks_order]
        vals_mf1 = [float(sub.loc[t, "mouse_macro_f1"]) for t in tasks_order]
        off = (idx - 0.5) * w if len(summary_df["mode"].unique()) > 1 else 0.0
        b1 = ax1.bar(x + off, vals_f1, width=w, color=col, alpha=0.92, label=lbl)
        b2 = ax2.bar(x + off, vals_mf1, width=w, color=col, alpha=0.92, label=lbl)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                if not np.isnan(h):
                    b.axes.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for ax, ttl in [(ax1, "Per-Spectrum Macro-F1 (LOMO Zero-Leakage)"), (ax2, "Per-Mouse Macro-F1 (LOMO Zero-Leakage)")]:
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Macro-F1 (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(ttl, fontsize=10.8, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle(f"Osteopetrosis Study (Q1–Q3 LOMO) — {args.model_type.upper()} ({args.regime})", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    p_bar = fig_dir / "fig_q1_q2_q3_lomo_comparison.png"
    fig.savefig(p_bar, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.insert(0, p_bar)

    # Summary Figure 2: Confusion Matrices for Q1 (All 14d), Q2a (Long Bone), Q2b (Skull), Q3a (18d HSCT vs oc/oc)
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4))
    cm_tasks = [
        ("Q1_14d_AllBones_3Genotypes", ["WT", "Rankl ko", "oc/oc"], "Q1: 14d All Bones"),
        ("Q2a_14d_LongBone_3Genotypes", ["WT", "Rankl ko", "oc/oc"], "Q2a: 14d Long Bone"),
        ("Q2b_14d_Skull_3Genotypes", ["WT", "Rankl ko", "oc/oc"], "Q2b: 14d Skull"),
        ("Q3a_18d_HSCT_vs_ococ", ["oc/oc", "HSCT"], "Q3a: 18d HSCT vs oc/oc"),
    ]
    for ax, (tn, cn, ttl) in zip(axes, cm_tasks):
        mobj = task_results[tn]["modes"]["pretrained_lpft"]
        cm = confusion_matrix(mobj["y_true"], mobj["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=cn).plot(cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"{ttl}\n(Spec F1={mobj['metrics']['spec_macro_f1']*100:.1f}%, Mouse F1={mobj['metrics'].get('subject_macro_f1',0)*100:.1f}%)", fontsize=9.2, fontweight="bold")
    fig.suptitle(f"Out-of-Fold LOMO Confusion Matrices — Pre-Trained {args.model_type.upper()}", fontsize=11.8, fontweight="bold", y=1.04)
    fig.tight_layout()
    p_cm = fig_dir / "fig_q1_q2_q3_confusion_matrices.png"
    fig.savefig(p_cm, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.insert(1, p_cm)

    # Q4: WT Bone Development Reference Curve + Diseased/HSCT Projection + 18d PCA
    q4_metrics, p_q4 = _run_q4_wt_development(
        X_all=X_all,
        pathology=pathology,
        age_num=age_num,
        mice=mice,
        bone_type=bone_type,
        model_type=args.model_type,
        model_cfg=model_cfg,
        ckpt_path=ckpt_path,
        device=device,
        fig_dir=fig_dir,
        out_dir=out_dir,
    )
    saved_figs.insert(2, p_q4)

    summary_txt = (
        f"=== OSTEOPETROSIS LOMO STUDY ({args.model_type.upper()} / {args.regime}) ===\n"
        + summary_df.to_string(index=False)
        + f"\n\nQ4 WT Development Curve (LOMO 24 WT mice): "
        f"Spec R2={q4_metrics['wt_lomo_spec_r2']:.3f} (MAE={q4_metrics['wt_lomo_spec_mae_days']:.2f}d) | "
        f"Mouse R2={q4_metrics['wt_lomo_mouse_r2']:.3f} (MAE={q4_metrics['wt_lomo_mouse_mae_days']:.2f}d)"
    )
    print("\n" + summary_txt, flush=True)
    (out_dir / "q4_wt_metrics.json").write_text(json.dumps(q4_metrics, indent=2), encoding="utf-8")

    nb_path = save_experiment_notebook(
        out_dir=out_dir,
        model_type=f"Renzo Osteopetrosis LOMO Study ({args.model_type.upper()} / {args.regime})",
        cfg=cfg_record,
        history_df=summary_df,
        figure_paths=saved_figs,
        summary_text=summary_txt,
        metrics_filename="renzo_lomo_summary.csv",
        metrics_section_title="## 2. Q1–Q3 Leave-One-Mouse-Out Summary (`renzo_lomo_summary.csv`)",
        show_all_rows=True,
    )
    print(f"\n[DONE] Renzo LOMO study saved in: {out_dir}")
    print(f"[DONE] Executed notebook saved at: {nb_path}")


if __name__ == "__main__":
    main()
