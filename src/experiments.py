"""Historial de iteraciones: cada fila de la tabla del informe es una corrida real."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from .data import KNOWN_OUTLIER_IDS, TARGET, make_pipeline
from .model import MLPConfig, MLPRegressor, rmse

N_FOLDS = 5
FOLD_SEED = 42
STABILITY_SEEDS = [42, 7, 0, 2024]   # CV repetida para separar senal de ruido

PIPE_RAW = dict(domain_na=False, ordinals=False, derived=False, skew_fix=False)
PIPE_DOMAIN = dict(domain_na=True, ordinals=False, derived=False, skew_fix=False)
PIPE_DERIV = dict(domain_na=True, ordinals=False, derived=True, skew_fix=False)
PIPE_ORD = dict(domain_na=True, ordinals=True, derived=True, skew_fix=False)
PIPE_SKEW = dict(domain_na=True, ordinals=False, derived=True, skew_fix=True)
# Elegido por la mejor media en stability_check; las diferencias caben en el ruido.
PIPE_BEST = PIPE_SKEW

ARCH_BIG = dict(hidden=(256, 256, 128, 64))
ARCH_WIDE = dict(hidden=(512, 256, 128))
MINIMAL = dict(hidden=(64,), activation="relu", wide=False, batchnorm=False,
               dropout=0.0, weight_decay=0.0, epochs=150)


@dataclass
class Iteration:
    """Una fila de la tabla 2.3."""
    id: str
    label: str
    kind: str = "mlp"                            # "mlp" | "ridge" | "gbm"
    pipe: dict = field(default_factory=lambda: dict(PIPE_BEST))
    cfg: dict = field(default_factory=dict)
    seeds: int = 1
    archs: list = field(default_factory=list)    # si se llena, ensemble de configuraciones
    drop_outliers: bool = False


def build_iterations(tuned: dict | None = None, top_cfgs: list | None = None) -> list[Iteration]:
    """Secuencia de iteraciones. Cada paso conserva lo que funciono y revierte lo que no."""
    ens = dict(ARCH_BIG, **(tuned or {}))
    top_cfgs = top_cfgs or [ARCH_BIG, ARCH_WIDE]
    base = dict(ARCH_BIG, epochs=150)
    return [
        Iteration("B1", "Baseline de referencia: regresion Ridge", kind="ridge"),
        Iteration("B2", "Baseline de referencia: HistGradientBoosting", kind="gbm"),
        Iteration("1", "MLP minimo 1x64 ReLU, target en dolares sin escalar",
                  pipe=PIPE_RAW, cfg=dict(MINIMAL, log_target=False, scale_target=False)),
        Iteration("2", "+ target log1p estandarizado (z-score)", pipe=PIPE_RAW, cfg=MINIMAL),
        Iteration("3", "+ imputacion por dominio (NA = 'no tiene')", pipe=PIPE_DOMAIN, cfg=MINIMAL),
        Iteration("4", "+ features derivadas (TotalSF, TotalBath, edades, flags)",
                  pipe=PIPE_DERIV, cfg=MINIMAL),
        Iteration("5", "+ codificacion ordinal de las variables de calidad",
                  pipe=PIPE_ORD, cfg=MINIMAL),
        Iteration("6", "sin ordinales, + log1p en features sesgadas (|skew| > 0.75)",
                  pipe=PIPE_SKEW, cfg=MINIMAL),
        Iteration("7", "+ red 256-256-128-64 con BatchNorm, dropout, weight decay, early stopping",
                  cfg=dict(base, wide=False)),
        Iteration("8", "+ arquitectura Wide & Deep (camino lineal directo)", cfg=base),
        Iteration("9", "+ hiperparametros ajustados por busqueda (MODELO FINAL)", cfg=ens),
        # El enunciado pide "un MLP": el ensemble se mide pero no se usa.
        Iteration("A0", "Ablacion: ensemble 3 configs x 3 semillas - medido, NO usado",
                  cfg=ens, seeds=3, archs=top_cfgs),
        Iteration("A1", "Ablacion: quitar los outliers 524 y 1299 del entrenamiento",
                  cfg=ens, drop_outliers=True),
        Iteration("A2", "Ablacion: perdida Huber en vez de MSE", cfg=dict(ens, loss="huber")),
        Iteration("A3", "Ablacion: pesos por muestra (y/mediana)^2",
                  cfg=dict(ens, weight_power=2.0)),
        Iteration("A4", "Ablacion: promedio movil exponencial de pesos (EMA)",
                  cfg=dict(ens, ema_decay=0.998)),
    ]


class PrepCache:
    """Cachea el preprocesamiento por (variante, fold): muchas iteraciones comparten pipeline."""

    def __init__(self, df: pd.DataFrame, folds: list):
        self.df, self.folds, self._c = df, folds, {}

    def get(self, pipe_kwargs: dict, k: int):
        key = (tuple(sorted(pipe_kwargs.items())), k)
        if key not in self._c:
            tr, va = self.folds[k]
            p = make_pipeline(**pipe_kwargs)
            self._c[key] = (p.fit_transform(self.df.iloc[tr]), p.transform(self.df.iloc[va]))
        return self._c[key]


def _fit_baseline(kind: str, Xtr, ytr):
    """Ridge / GBM ajustado sobre log1p(y); predice en espacio log."""
    m = (RidgeCV(alphas=np.logspace(-2, 3, 30)) if kind == "ridge"
         else HistGradientBoostingRegressor(random_state=0, max_iter=400, learning_rate=0.05))
    return m.fit(Xtr, np.log1p(ytr))


def _to_usd(log_pred: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """Destransforma y acota al rango plausible. Los limites salen de todo train.csv,
    que es exactamente la informacion disponible al predecir el test real."""
    return np.clip(np.expm1(np.clip(log_pred, -20, 20)), y_ref.min() * 0.5, y_ref.max() * 1.5)


def _mask_outliers(df: pd.DataFrame, y: np.ndarray, pred: np.ndarray):
    m = ~df["Id"].isin(KNOWN_OUTLIER_IDS).values
    return y[m], pred[m]


def run_iteration(it: Iteration, df: pd.DataFrame, y: np.ndarray, cache: PrepCache,
                  collect_history: bool = False) -> dict:
    """Corre una iteracion con CV y devuelve OOF, metricas por fold e historial."""
    t0 = time.time()
    oof = np.zeros(len(y))          # siempre en dolares: cada modelo destransforma con su scaler
    per_fold, tr_usd, tr_log, history = [], [], [], None
    drop_idx = set(np.flatnonzero(df["Id"].isin(KNOWN_OUTLIER_IDS).values)) if it.drop_outliers else set()

    for k in range(len(cache.folds)):
        tr, va = cache.folds[k]
        Xtr, Xva = cache.get(it.pipe, k)
        ytr = y[tr]
        if drop_idx:
            # Solo del entrenamiento: el fold de validacion queda intacto.
            keep = np.array([i for i, g in enumerate(tr) if g not in drop_idx])
            Xtr, ytr = Xtr[keep], ytr[keep]

        if it.kind in ("ridge", "gbm"):
            fitted = _fit_baseline(it.kind, Xtr, ytr)
            oof[va] = _to_usd(fitted.predict(Xva), y)
            in_sample = _to_usd(fitted.predict(Xtr), y)
        else:
            preds, preds_tr = [], []
            for a, arch in enumerate(it.archs or [{}]):
                for s in range(it.seeds):
                    cfg = MLPConfig(**{**it.cfg, **arch, "seed": 1000 * a + 100 * s + k})
                    m = MLPRegressor(cfg).fit(Xtr, ytr, Xva, y[va])
                    preds.append(m.predict(Xva))
                    preds_tr.append(m.predict(Xtr))
                    if collect_history and k == 0 and a == 0 and s == 0:
                        history = pd.DataFrame(m.history_)
            oof[va] = np.mean(preds, axis=0)
            in_sample = np.mean(preds_tr, axis=0)
        per_fold.append(rmse(y[va], oof[va]))
        tr_usd.append(rmse(ytr, in_sample))
        tr_log.append(rmse(np.log1p(ytr), np.log1p(in_sample)))

    return {
        "id": it.id, "label": it.label,
        "rmse_train_usd": float(np.mean(tr_usd)),
        "rmse_train_log": float(np.mean(tr_log)),
        "rmse_usd": rmse(y, oof),
        "rmse_log": rmse(np.log1p(y), np.log1p(oof)),
        "rmse_usd_std": float(np.std(per_fold)),
        "rmse_usd_sin_outliers": rmse(*_mask_outliers(df, y, oof)),
        "segundos": round(time.time() - t0, 1),
        "_oof": oof, "_history": history,
    }


def search_hyperparams(df, y, cache, verbose=True) -> tuple[dict, list, pd.DataFrame]:
    """Busqueda pequena; gana el menor logRMSE. Devuelve tambien las 3 mejores configs."""
    # OneCycleLR anneala sobre el total de epocas: la duracion es un hiperparametro.
    base = dict(lr=3e-3, dropout=0.2, weight_decay=1e-2, epochs=150, batch_size=128)
    grid = [base] + [dict(base, **v) for v in (
        dict(epochs=50), dict(epochs=300),
        dict(lr=1e-3), dict(lr=6e-3),
        dict(dropout=0.0), dict(dropout=0.1), dict(dropout=0.35),
        dict(weight_decay=1e-4), dict(weight_decay=5e-2),
        dict(batch_size=64), dict(batch_size=256),
        dict(hidden=(64,)), dict(hidden=(256, 128)), dict(hidden=(512, 256, 128)),
        dict(wide=False),   # el camino lineal directo tambien se somete a la busqueda
    )]
    rows = []
    for g in grid:
        r = run_iteration(Iteration("hp", "busqueda", cfg=dict(ARCH_BIG, **g)), df, y, cache)
        rows.append({**dict(ARCH_BIG, **g), "rmse_log": r["rmse_log"], "rmse_usd": r["rmse_usd"]})
        if verbose:
            print(f"    {g} -> logRMSE {r['rmse_log']:.4f} | ${r['rmse_usd']:,.0f}", flush=True)
    ranked = sorted(rows, key=lambda r: r["rmse_log"])
    strip = lambda r: {k: v for k, v in r.items() if k not in ("rmse_log", "rmse_usd")}
    return strip(ranked[0]), [strip(r) for r in ranked[:3]], pd.DataFrame(rows)


def stability_check(df: pd.DataFrame, y: np.ndarray, verbose=True) -> pd.DataFrame:
    """CV repetida sobre las variantes de preprocesamiento.

    Justifica por que no se persiguen diferencias pequenas: la dispersion entre
    semillas de fold es del mismo tamano que los efectos medidos.
    """
    variants = {"RAW": PIPE_RAW, "DOMAIN": PIPE_DOMAIN, "DOMAIN+deriv": PIPE_DERIV,
                "DOMAIN+deriv+ordinal": PIPE_ORD, "DOMAIN+deriv+skew": PIPE_SKEW}
    caches = {s: PrepCache(df, list(KFold(N_FOLDS, shuffle=True, random_state=s).split(df)))
              for s in STABILITY_SEEDS}
    rows = []
    for name, pipe in variants.items():
        logs, usds = [], []
        for s in STABILITY_SEEDS:
            r = run_iteration(Iteration("st", name, pipe=pipe, cfg=MINIMAL), df, y, caches[s])
            logs.append(r["rmse_log"]); usds.append(r["rmse_usd"])
        rows.append({"variante": name, "rmse_log_media": np.mean(logs), "rmse_log_std": np.std(logs),
                     "rmse_usd_media": np.mean(usds), "rmse_usd_std": np.std(usds)})
        if verbose:
            print(f"    {name:22s} logRMSE {np.mean(logs):.4f} +-{np.std(logs):.4f} "
                  f"| ${np.mean(usds):,.0f} +-{np.std(usds):,.0f}", flush=True)
    return pd.DataFrame(rows)


def blend_ablation(oof_mlp, oof_ridge, oof_gbm, y) -> dict:
    """Mide (sin usarlo) el blend con Ridge/GBM; el enunciado pide un MLP.
    Los pesos se buscan sobre el propio OOF, asi que el numero es optimista."""
    lm, lr_, lg = (np.log1p(p) for p in (oof_mlp, oof_ridge, oof_gbm))
    best = None
    for wm in np.arange(0.0, 1.001, 0.05):
        for wr in np.arange(0.0, 1.001 - wm + 1e-9, 0.05):
            wg = 1 - wm - wr
            bl = wm * lm + wr * lr_ + wg * lg
            r = rmse(y, np.expm1(bl))
            if best is None or r < best["rmse_usd"]:
                best = {"rmse_usd": r, "rmse_log": rmse(np.log1p(y), bl),
                        "w_mlp": round(float(wm), 2), "w_ridge": round(float(wr), 2),
                        "w_gbm": round(float(wg), 2)}
    return best


def run_all(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Corre la secuencia completa y devuelve la tabla del informe + detalles."""
    y = df[TARGET].values.astype(float)
    folds = list(KFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED).split(df))
    cache = PrepCache(df, folds)

    if verbose:
        print("  [1/3] estabilidad del preprocesamiento (CV repetida)...", flush=True)
    stability = stability_check(df, y, verbose)

    if verbose:
        print("  [2/3] busqueda de hiperparametros...", flush=True)
    tuned, top_cfgs, hp_table = search_hyperparams(df, y, cache, verbose)
    if verbose:
        print(f"    mejor: {tuned}", flush=True)
        print("  [3/3] iteraciones...", flush=True)

    rows, detail = [], {}
    for it in build_iterations(tuned, top_cfgs):
        r = run_iteration(it, df, y, cache, collect_history=True)
        detail[it.id] = r
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        if verbose:
            print(f"    [{r['id']:>3}] train {r['rmse_train_log']:.4f} | val {r['rmse_log']:.4f} "
                  f"| ${r['rmse_usd']:>7,.0f} (+-{r['rmse_usd_std']:,.0f}) "
                  f"| sin outliers ${r['rmse_usd_sin_outliers']:>7,.0f} "
                  f"| {r['segundos']:>6.1f}s  {r['label']}", flush=True)

    blend = blend_ablation(detail["9"]["_oof"], detail["B1"]["_oof"], detail["B2"]["_oof"], y)
    rows.append({"id": "A5", "label": f"Ablacion: blend MLP/Ridge/GBM ({blend['w_mlp']}/"
                                      f"{blend['w_ridge']}/{blend['w_gbm']}) - medido, NO usado",
                 "rmse_train_usd": np.nan, "rmse_train_log": np.nan,
                 "rmse_usd": blend["rmse_usd"], "rmse_log": blend["rmse_log"],
                 "rmse_usd_std": np.nan, "rmse_usd_sin_outliers": np.nan, "segundos": 0.0})
    if verbose:
        print(f"    [ A5] blend medido: logRMSE {blend['rmse_log']:.4f} | ${blend['rmse_usd']:,.0f}",
              flush=True)

    return pd.DataFrame(rows), {"detail": detail, "tuned": tuned, "top_cfgs": top_cfgs,
                                "hp_table": hp_table, "stability": stability, "blend": blend,
                                "folds": folds, "y": y}
