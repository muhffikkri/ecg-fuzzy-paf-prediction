"""Plotting utilities. Save PNG (150/300 dpi) and SVG where supported."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix


def _finish(fig, path_stem: str, dpi: int = 300, svg: bool = True) -> List[str]:
    out = []
    p_png = str(path_stem) + ".png"
    fig.savefig(p_png, dpi=dpi, bbox_inches="tight")
    out.append(p_png)
    if svg:
        p_svg = str(path_stem) + ".svg"
        try:
            fig.savefig(p_svg, bbox_inches="tight")
            out.append(p_svg)
        except Exception:
            pass
    plt.close(fig)
    return out


def plot_signal_raw_filtered(raw: np.ndarray, filtered: np.ndarray, fs: float,
                             r_peaks: np.ndarray, p_windows: List[Dict],
                             window_info: Dict, path_stem: str, dpi: int = 300) -> List[str]:
    t = np.arange(len(raw)) / fs
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(t, raw, lw=0.7, color="steelblue", label="Raw (mV)")
    ax[0].set_ylabel("Amplitudo (mV)")
    ax[0].set_title(f"Sinyal mentah — jendela {window_info.get('window_start_sec', 0):.1f}–{window_info.get('window_end_sec', 0):.1f} s")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.2)
    ax[1].plot(t, filtered, lw=0.7, color="darkgreen", label="Terfilter (mV)")
    if len(r_peaks) > 0:
        ax[1].plot(t[r_peaks], filtered[r_peaks], "rv", ms=4, label="Puncak R (deteksi)")
    for i, w in enumerate(p_windows):
        if not w.get("valid"):
            continue
        s, e = w["p_start"], w["p_end"]
        ax[1].axvspan(t[s], t[e], color="orange", alpha=0.25, label="Jendela P (DWT)" if i == 0 else None)
    ax[1].set_xlabel("Waktu relatif jendela (s)")
    ax[1].set_ylabel("Amplitudo (mV)")
    ax[1].set_title("Sinyal terfilter, puncak R, dan jendela gelombang P")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_feature_distributions(features: pd.DataFrame, path_stem: str, dpi: int = 300) -> List[str]:
    cols = [c for c in ["p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis"] if c in features.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4))
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        for lab, grp in features.groupby("label_name", dropna=False):
            ax.hist(pd.to_numeric(grp[col], errors="coerce").dropna(), bins=15, alpha=0.6, label=str(lab))
        ax.set_xlabel(col)
        ax.set_ylabel("Frekuensi")
        ax.set_title(f"Distribusi {col}")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_fcm_projection(X: np.ndarray, labels_hard: np.ndarray, centers: np.ndarray, feature_names: Sequence[str], path_stem: str, dpi: int = 300) -> List[str]:
    from sklearn.decomposition import PCA
    fig, ax = plt.subplots(figsize=(7, 6))
    if X.shape[1] >= 2:
        pca = PCA(n_components=2).fit(X)
        p = pca.transform(X)
        c2 = pca.transform(centers)
    else:
        p = np.column_stack([X[:, 0], np.zeros(len(X))])
        c2 = np.column_stack([centers[:, 0], np.zeros(len(centers))])
    for k in np.unique(labels_hard):
        m = labels_hard == k
        ax.scatter(p[m, 0], p[m, 1], s=18, alpha=0.6, label=f"Klaster {k}")
    ax.scatter(c2[:, 0], c2[:, 1], marker="X", s=180, c="black", label="Pusat FCM")
    ax.set_xlabel("Komponen utama 1")
    ax.set_ylabel("Komponen utama 2")
    ax.set_title(f"Proyeksi klaster FCM (fitur: {', '.join(feature_names)})")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_cluster_validation(selection_df: pd.DataFrame, path_stem: str, dpi: int = 300) -> List[str]:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    c = selection_df["n_clusters"].to_numpy()
    if "silhouette" in selection_df:
        s = selection_df["silhouette"].to_numpy(dtype=float)
        ax1.plot(c, s, "o-", color="tab:blue", label="Silhouette (maks lebih baik)")
        ax1.set_ylabel("Silhouette", color="tab:blue")
    ax2 = ax1.twinx()
    if "davies_bouldin" in selection_df:
        d = selection_df["davies_bouldin"].to_numpy(dtype=float)
        ax2.plot(c, d, "s--", color="tab:red", label="Davies–Bouldin (min lebih baik)")
        ax2.set_ylabel("Davies–Bouldin", color="tab:red")
    ax1.set_xlabel("Jumlah klaster kandidat c")
    ax1.set_title("Validasi klaster pada data latih")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_membership_before_after(centers_before: np.ndarray, sigmas_before: np.ndarray,
                                 centers_after: np.ndarray, sigmas_after: np.ndarray,
                                 feature_names: Sequence[str], path_stem: str, dpi: int = 300) -> List[str]:
    R, D = centers_before.shape
    fig, axes = plt.subplots(D, 1, figsize=(10, 3 * D), squeeze=False)
    xs = []
    for k in range(D):
        lo = min(centers_before[:, k].min(), centers_after[:, k].min()) - 3 * max(sigmas_before[:, k].max(), sigmas_after[:, k].max())
        hi = max(centers_before[:, k].max(), centers_after[:, k].max()) + 3 * max(sigmas_before[:, k].max(), sigmas_after[:, k].max())
        xs.append(np.linspace(lo, hi, 200))
    for r in range(R):
        for k in range(D):
            x = xs[k]
            mb = np.exp(-((x - centers_before[r, k]) ** 2) / (2 * sigmas_before[r, k] ** 2))
            ma = np.exp(-((x - centers_after[r, k]) ** 2) / (2 * sigmas_after[r, k] ** 2))
            axes[k][0].plot(x, mb, ls="--", alpha=0.6, label=f"R{r} sebelum" if k == 0 else None)
            axes[k][0].plot(x, ma, lw=1.8, label=f"R{r} sesudah" if k == 0 else None)
            axes[k][0].set_xlabel(feature_names[k] if k < len(feature_names) else f"fitur {k+1}")
            axes[k][0].set_ylabel("Derajat keanggotaan μ")
            axes[k][0].set_ylim(0, 1.05)
            axes[k][0].grid(alpha=0.2)
            axes[k][0].set_title(f"Fungsi keanggotaan Gaussian — fitur {feature_names[k] if k < len(feature_names) else k+1}")
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_training_history(history: List[Dict], path_stem: str, dpi: int = 300) -> List[str]:
    if not history:
        return []
    fig, ax = plt.subplots(figsize=(8, 5))
    ep = [h["epoch"] for h in history]
    loss = [h["loss_mse"] for h in history]
    ax.plot(ep, loss, lw=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (target biner 0/1)")
    ax.set_title("Riwayat pelatihan ANFIS (fold aggregat atau fold terpilih)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_confusion_matrices(cm_list: List[Tuple[np.ndarray, int]], path_stem: str, dpi: int = 300) -> List[str]:
    n = len(cm_list)
    if n == 0:
        return []
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows), squeeze=False)
    for idx, (cm, fold) in enumerate(cm_list):
        ax = axes[idx // cols][idx % cols]
        im = ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["0 distant", "1 pre-PAF"])
        ax.set_yticklabels(["0 distant", "1 pre-PAF"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"Matriks kebingungan — fold {fold}")
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, path_stem: str, dpi: int = 300) -> List[str]:
    if len(np.unique(y_true)) < 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "ROC-AUC tidak dapat dihitung: fold tidak memiliki kedua kelas.", ha="center", va="center")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("Kurva ROC (agregat)")
        return _finish(fig, path_stem, dpi=dpi)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    from sklearn.metrics import auc
    a = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"Model (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Acak")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC (agregat)")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_metric_comparison(comparison: pd.DataFrame, path_stem: str, dpi: int = 300) -> List[str]:
    if comparison.empty:
        return []
    metrics = [c for c in ["accuracy_mean", "precision_mean", "recall_sensitivity_mean", "f1_score_mean", "roc_auc_mean"] if c in comparison.columns]
    plot_df = comparison.set_index("model")[metrics].T
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_ylabel("Nilai metrik (mean)")
    ax.set_title("Perbandingan metrik antar model")
    ax.legend(title="Model")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_inference_trace(trace_row: Dict, path_stem: str, dpi: int = 300) -> List[str]:
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["μ rata-rata", "firing w", "normalized wbar", "rule output"]
    vals = []
    for key in ["mean_mu", "w", "wbar", "rule_output"]:
        v = trace_row.get(key)
        if v is None:
            v = 0
        if isinstance(v, (list, tuple, np.ndarray)):
            vals.append(np.asarray(v, dtype=float))
        else:
            vals.append(np.array([float(v)]))
    x = np.arange(max(len(v) for v in vals))
    for lab, v in zip(labels, vals):
        ax.plot(x[:len(v)], v, "o-", label=lab)
    ax.set_xlabel("Aturan / agregat")
    ax.set_ylabel("Nilai")
    ax.set_title("Jejak inferensi sampel tunggal")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)


def plot_inference_examples(trace: pd.DataFrame, path_stem: str, dpi: int = 300) -> List[str]:
    """Plot one correct and one incorrect sample: rule activation + Gaussian membership."""
    if trace.empty:
        return []
    correct = trace[trace.get("correct") == True] if "correct" in trace else trace.iloc[0:0]
    incorrect = trace[trace.get("correct") == False] if "correct" in trace else trace.iloc[0:0]
    picks = []
    if len(correct):
        gap = (correct["y_score"].astype(float) - correct["threshold"].astype(float)).abs()
        picks.append(("Prediksi benar", correct.loc[gap.idxmax()]))
    if len(incorrect):
        gap = (incorrect["y_score"].astype(float) - incorrect["threshold"].astype(float)).abs()
        picks.append(("Prediksi salah", incorrect.loc[gap.idxmax()]))
    if not picks:
        picks.append(("Contoh sampel", trace.iloc[0]))

    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(6.2 * n, 8), squeeze=False)
    for col, (title, row) in enumerate(picks):
        w = np.array([float(x) for x in str(row["w"]).split(",") if x != ""])
        wbar = np.array([float(x) for x in str(row["wbar"]).split(",") if x != ""])
        rout = np.array([float(x) for x in str(row["rule_output"]).split(",") if x != ""])
        rules = np.arange(len(w))
        ax = axes[0][col]
        width = 0.27
        ax.bar(rules - width, w, width=width, label="firing w")
        ax.bar(rules, wbar, width=width, label="w̄ ternormalisasi")
        ax.bar(rules + width, rout, width=width, label="keluaran lokal f_r")
        ax.set_xticks(rules)
        ax.set_xticklabels([f"R{r}" for r in rules])
        ax.set_ylabel("Nilai")
        ax.set_title(
            f"{title}\n{row.get('record_name', '?')} | skor={row.get('y_score', float('nan')):.3f} "
            f"| ambang={row.get('threshold', float('nan')):.2f}\n"
            f"aktual={int(row.get('y_true', -1))}, prediksi={int(row.get('y_pred', -1))}"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        # membership heatmap
        ax2 = axes[1][col]
        mu_cols = [c for c in trace.columns if c.startswith("mu_rule")]
        mu = np.array([[float(row[c]) for c in mu_cols if c.endswith(f"feature{k+1}")]
                       for k in range(3)])
        im = ax2.imshow(mu, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        for r in range(mu.shape[0]):
            for k in range(mu.shape[1]):
                ax2.text(k, r, f"{mu[r, k]:.2f}", ha="center", va="center",
                         color="white" if mu[r, k] < 0.6 else "black", fontsize=8)
        ax2.set_xticks(range(mu.shape[1]))
        ax2.set_xticklabels([f"R{r}" for r in range(mu.shape[1])])
        ax2.set_yticks(range(mu.shape[0]))
        ax2.set_yticklabels(["x1", "x2", "x3"])
        ax2.set_xlabel("Aturan")
        ax2.set_ylabel("Fitur")
        ax2.set_title("Derajat keanggotaan Gaussian μ")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _finish(fig, path_stem, dpi=dpi)

