"""Figuras del informe: EDA (2.1), curvas de entrenamiento (2.3) y errores (2.4)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import KNOWN_OUTLIER_IDS, TARGET

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#2b6cb0", "#c05621", "#718096"


def _save(fig, outdir: Path, name: str) -> Path:
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def eda_figures(df: pd.DataFrame, outdir: Path) -> dict:
    """Distribucion del target, nulos, correlaciones y relacion feature-target."""
    outdir.mkdir(parents=True, exist_ok=True)
    y = df[TARGET]
    out = {}

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(y, bins=50, color=C1)
    ax[0].set(title=f"SalePrice (sesgo = {y.skew():.2f})", xlabel="USD", ylabel="frecuencia")
    ax[1].hist(np.log1p(y), bins=50, color=C2)
    ax[1].set(title=f"log1p(SalePrice) (sesgo = {np.log1p(y).skew():.2f})", xlabel="log(USD)")
    out["target"] = _save(fig, outdir, "01_target.png")

    na = df.isna().sum()
    na = na[na > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    colors = [C2 if c in ("LotFrontage", "MasVnrArea", "Electrical") else C1 for c in na.index]
    ax.barh(na.index, na.values / len(df) * 100, color=colors)
    ax.set(title="Valores nulos (naranja = ausencia real; azul = 'no tiene')", xlabel="% de filas")
    out["nulos"] = _save(fig, outdir, "02_nulos.png")

    num = df.select_dtypes(include=np.number).drop(columns=["Id"])
    top = num.corr()[TARGET].abs().sort_values(ascending=False)[1:16].index
    cm = num[list(top) + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=90)
    ax.set_yticks(range(len(cm)), cm.columns)
    ax.set_title("Correlacion: 15 numericas mas ligadas al precio")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    out["correlacion"] = _save(fig, outdir, "03_correlacion.png")

    mask = df["Id"].isin(KNOWN_OUTLIER_IDS)
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    for ax, col in zip(axes, ["GrLivArea", "OverallQual", "TotalBsmtSF", "YearBuilt"]):
        ax.scatter(df.loc[~mask, col], y[~mask], s=6, alpha=0.4, color=C1)
        ax.scatter(df.loc[mask, col], y[mask], s=40, color="red", marker="x", label="outliers")
        ax.set(xlabel=col, ylabel=TARGET if col == "GrLivArea" else "")
    axes[0].legend(fontsize=7)
    fig.suptitle("Relacion con el precio (rojo = ventas 'Partial' anomalas 524 y 1299)", y=1.04)
    out["features"] = _save(fig, outdir, "04_features_vs_target.png")

    order = df.groupby("Neighborhood")[TARGET].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.boxplot([df.loc[df.Neighborhood == n, TARGET] for n in order], tick_labels=order,
               flierprops=dict(markersize=2))
    ax.set(title="Precio por vecindario", ylabel="USD")
    ax.tick_params(axis="x", rotation=90)
    out["vecindario"] = _save(fig, outdir, "05_vecindario.png")
    return out


def training_curves(detail: dict, outdir: Path, ids: list[str]) -> Path:
    """Curvas de RMSE en dolares por epoca: underfitting, overfitting y early stopping."""
    outdir.mkdir(parents=True, exist_ok=True)
    ids = [i for i in ids if detail.get(i, {}).get("_history") is not None]
    fig, axes = plt.subplots(1, len(ids), figsize=(3.1 * len(ids), 2.9), squeeze=False)
    for ax, i in zip(axes[0], ids):
        h = detail[i]["_history"]
        ax.plot(h.epoch, h.train_rmse_usd / 1000, color=C1, label="entrenamiento")
        ax.plot(h.epoch, h.val_rmse_usd / 1000, color=C2, label="validacion")
        ax.axvline(int(h.val_rmse_z.idxmin()), color=C3, ls="--", lw=1)
        ax.set(title=f"Iteracion {i}", xlabel="epoca", ylabel="RMSE (miles de USD)",
               ylim=(0, min(120, h.val_rmse_usd.max() / 1000 * 1.1)))
        ax.legend(fontsize=7)
    return _save(fig, outdir, "06_curvas.png")


def iterations_figure(table: pd.DataFrame, outdir: Path) -> Path:
    """Progreso del RMSE a lo largo de las iteraciones (sin la fallida ni las ablaciones)."""
    outdir.mkdir(parents=True, exist_ok=True)
    # Se omiten los baselines y la iteracion 1, que queda fuera de escala.
    t = table[table.id.str.fullmatch(r"[2-9]")].copy()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(t.id, t.rmse_usd / 1000, color=C1)
    ax.axhline(t.rmse_usd.min() / 1000, color=C2, ls="--", lw=1, label="mejor")
    for x, v in zip(t.id, t.rmse_usd):
        ax.text(x, v / 1000 + 0.15, f"{v/1000:.1f}", ha="center", fontsize=7)
    ax.set(title="RMSE de validacion por iteracion",
           ylabel="RMSE (miles de USD)", ylim=(25, t.rmse_usd.max() / 1000 * 1.05))
    ax.legend(fontsize=7)
    return _save(fig, outdir, "07_iteraciones.png")


def error_figures(df: pd.DataFrame, y: np.ndarray, oof: np.ndarray, outdir: Path) -> dict:
    """Analisis de residuos del modelo final."""
    outdir.mkdir(parents=True, exist_ok=True)
    res = oof - y
    out = {}

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.1))
    ax[0].scatter(oof, res, s=6, alpha=0.4, color=C1)
    ax[0].axhline(0, color=C3, lw=1)
    ax[0].set(xlabel="prediccion (USD)", ylabel="residuo (USD)", title="Residuos vs prediccion")

    lim = [0, max(y.max(), oof.max()) * 1.02]
    ax[1].scatter(y, oof, s=6, alpha=0.4, color=C1)
    ax[1].plot(lim, lim, color=C3, lw=1)
    ax[1].set(xlabel="precio real (USD)", ylabel="prediccion (USD)",
              title="Prediccion vs real", xlim=lim, ylim=lim)

    dec = pd.qcut(y, 10, labels=False)
    rms = [np.sqrt(np.mean(res[dec == d] ** 2)) for d in range(10)]
    med = [np.median(y[dec == d]) for d in range(10)]
    ax[2].bar(range(10), rms, color=C1)
    ax[2].set(xlabel="decil de precio real", ylabel="RMSE (USD)", title="Error por decil de precio")
    ax[2].set_xticks(range(10), [f"{m/1000:.0f}k" for m in med], rotation=45, fontsize=7)
    out["residuos"] = _save(fig, outdir, "08_residuos.png")

    err = pd.DataFrame({"nb": df.Neighborhood.values, "e": np.abs(res)})
    g = err.groupby("nb").e.mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(g.index, g.values, color=C1)
    ax.axhline(np.abs(res).mean(), color=C2, ls="--", lw=1, label="error medio global")
    ax.set(title="Error absoluto medio por vecindario", ylabel="USD")
    ax.tick_params(axis="x", rotation=90)
    ax.legend(fontsize=7)
    out["vecindario"] = _save(fig, outdir, "09_error_vecindario.png")
    return out


def worst_cases(df: pd.DataFrame, y: np.ndarray, oof: np.ndarray, n: int = 10) -> pd.DataFrame:
    """Los n casos peor predichos, para la discusion de errores."""
    i = np.argsort(-np.abs(oof - y))[:n]
    return pd.DataFrame({
        "Id": df.Id.values[i], "real": y[i].round(0), "predicho": oof[i].round(0),
        "error": (oof[i] - y[i]).round(0), "GrLivArea": df.GrLivArea.values[i],
        "OverallQual": df.OverallQual.values[i], "SaleCondition": df.SaleCondition.values[i],
        "Neighborhood": df.Neighborhood.values[i],
    })
