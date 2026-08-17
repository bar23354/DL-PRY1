"""Pipeline completo. Un solo comando: EDA, iteraciones, modelo final y artefactos.

    python main.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from src.data import TARGET, load_raw, make_pipeline
from src.experiments import PIPE_BEST, run_all
from src.model import MLPConfig, MLPRegressor, rmse
from src.plots import (eda_figures, error_figures, iterations_figure, training_curves,
                       worst_cases)

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "train.csv"
ART, OUT = ROOT / "artifacts", ROOT / "outputs"
FIG = OUT / "figures"
VAL_FRACTION = 0.15          # reservado para el early stopping del modelo final
FINAL_SEED = 42


def train_final_model(df, cfg_kwargs: dict):
    """Entrena UN solo MLP sobre train.csv y devuelve modelo, preprocesador y metricas.

    El enunciado pide un MLP, no un ensemble: se entrena un unico modelo. El
    preprocesador se ajusta con todo el dataset (sus estadisticas no usan el target);
    el modelo reserva una fraccion para el early stopping.
    """
    y = df[TARGET].values.astype(float)
    pipe = make_pipeline(**PIPE_BEST)
    X = pipe.fit_transform(df)

    # Estratificado por decil de precio para que la validacion cubra todo el rango.
    strata = np.digitize(y, np.quantile(y, np.linspace(0.1, 0.9, 9)))
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=VAL_FRACTION,
                                          random_state=FINAL_SEED, stratify=strata)
    model = MLPRegressor(MLPConfig(**{**cfg_kwargs, "seed": FINAL_SEED})).fit(Xtr, ytr, Xva, yva)
    pred = model.predict(Xva)
    return model, pipe, {
        "holdout_rmse_usd": rmse(yva, pred),
        "holdout_rmse_log": rmse(np.log1p(yva), np.log1p(pred)),
        "holdout_n": int(len(yva)),
        "mejor_epoca": int(model.best_epoch_),
        "epocas_corridas": int(len(model.history_)),
        "n_features": int(X.shape[1]),
    }


def main() -> None:
    t0 = time.time()
    for d in (ART, FIG):
        d.mkdir(parents=True, exist_ok=True)

    print("== 1. Carga y EDA ==", flush=True)
    df = load_raw(DATA)
    y = df[TARGET].values.astype(float)
    print(f"  {df.shape[0]} filas x {df.shape[1]} columnas | target {TARGET}", flush=True)
    eda_figures(df, FIG)

    print("== 2. Iteraciones ==", flush=True)
    table, det = run_all(df)
    table.to_csv(OUT / "iterations.csv", index=False)
    det["stability"].to_csv(OUT / "estabilidad_preprocesamiento.csv", index=False)
    det["hp_table"].to_csv(OUT / "busqueda_hiperparametros.csv", index=False)

    print("== 3. Figuras de resultados ==", flush=True)
    for k in ("2", "7", "9"):
        h = det["detail"][k].get("_history")
        if h is not None:
            h.to_csv(OUT / f"curva_iteracion_{k}.csv", index=False)
    training_curves(det["detail"], FIG, ["2", "7", "9"])
    iterations_figure(table, FIG)
    oof = det["detail"]["9"]["_oof"]           # OOF del modelo final
    error_figures(df, y, oof, FIG)
    worst_cases(df, y, oof).to_csv(OUT / "peores_casos.csv", index=False)

    print("== 4. Modelo final (un solo MLP sobre todo train.csv) ==", flush=True)
    model, pipe, final = train_final_model(df, det["tuned"])
    joblib.dump(pipe, ART / "preprocessor.joblib")
    torch.save(model.state_dict(), ART / "model.pt")
    (ART / "config.json").write_text(json.dumps({
        "cfg": det["tuned"], "pipe": PIPE_BEST, "target": TARGET,
        "val_fraction": VAL_FRACTION, "seed": FINAL_SEED,
    }, indent=2, default=str), encoding="utf-8")
    print(f"  holdout interno ({final['holdout_n']} filas): "
          f"${final['holdout_rmse_usd']:,.0f} | logRMSE {final['holdout_rmse_log']:.4f}", flush=True)

    metrics = {
        "modelo_final": "MLP unico (iteracion 9)",
        "config": det["tuned"],
        "cv_5fold_rmse_usd": float(table.loc[table.id == "9", "rmse_usd"].iloc[0]),
        "cv_5fold_rmse_log": float(table.loc[table.id == "9", "rmse_log"].iloc[0]),
        "cv_5fold_rmse_usd_std": float(table.loc[table.id == "9", "rmse_usd_std"].iloc[0]),
        "cv_5fold_rmse_train_log": float(table.loc[table.id == "9", "rmse_train_log"].iloc[0]),
        **final,
        "ensemble_medido_no_usado": float(table.loc[table.id == "A0", "rmse_usd"].iloc[0]),
        "blend_medido_no_usado": det["blend"],
        "minutos": round((time.time() - t0) / 60, 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    print(f"\n== Listo en {metrics['minutos']} min ==")
    print(f"  CV 5-fold (iteracion 9): ${metrics['cv_5fold_rmse_usd']:,.0f} "
          f"(+-{metrics['cv_5fold_rmse_usd_std']:,.0f}) | logRMSE {metrics['cv_5fold_rmse_log']:.4f}")
    print(f"  artefactos -> {ART}\n  resultados -> {OUT}")


if __name__ == "__main__":
    main()
