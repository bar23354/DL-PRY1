"""Predice sobre un CSV nuevo con el modelo guardado. Sin pasos manuales.

    python predict.py --test data/test.csv

Si el CSV trae la columna SalePrice, ademas reporta el RMSE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from score import report, score
from src.data import ID, TARGET, load_raw
from src.model import MLPRegressor

ROOT = Path(__file__).parent
ART, OUT = ROOT / "artifacts", ROOT / "outputs"


def load_model():
    """Carga preprocesador y modelo desde disco; no depende de nada en memoria."""
    if not (ART / "model.pt").exists():
        raise SystemExit("Faltan artefactos. Corre primero:  python main.py")
    pipe = joblib.load(ART / "preprocessor.joblib")
    model = MLPRegressor.from_state(torch.load(ART / "model.pt", weights_only=False))
    cfg = json.loads((ART / "config.json").read_text(encoding="utf-8"))
    return pipe, model, cfg


def predict(test_path: str | Path, out_path: str | Path | None = None,
            truth_path: str | Path | None = None) -> pd.DataFrame:
    """Aplica el mismo pipeline del entrenamiento y devuelve Id + prediccion."""
    pipe, model, _ = load_model()
    df = load_raw(test_path)
    X = pipe.transform(df)          # mismas transformaciones y mismos parametros que en train
    pred = model.predict(X)

    ids = df[ID].values if ID in df.columns else np.arange(1, len(df) + 1)
    result = pd.DataFrame({ID: ids, TARGET: pred})
    out_path = Path(out_path) if out_path else OUT / "predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"{len(result)} predicciones -> {out_path}")
    print(f"  rango ${pred.min():,.0f} - ${pred.max():,.0f} | mediana ${np.median(pred):,.0f}")
    if ID not in df.columns:
        print(f"  AVISO: el archivo no traia columna {ID}; se numeraron 1..{len(df)}.")

    # El RMSE se delega a score.py para que la cuenta sea la misma que la de cualquier otro.
    if truth_path:
        report(score(str(out_path), str(truth_path)))
    elif TARGET in df.columns:
        report(score(str(out_path), str(test_path)))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Genera predicciones con el MLP entrenado.")
    ap.add_argument("--test", default="data/test.csv", help="CSV/XLSX de prueba")
    ap.add_argument("--out", default=None, help="destino del CSV de predicciones")
    ap.add_argument("--truth", default=None,
                    help="CSV con los precios reales, si vienen en archivo aparte")
    a = ap.parse_args()
    predict(a.test, a.out, a.truth)
