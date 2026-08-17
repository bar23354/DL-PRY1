"""Calcula el RMSE entre predicciones y valores reales. Independiente del modelo.

    python score.py --pred predictions.csv --truth truth.csv

No carga artefactos ni depende de este proyecto: sirve para puntuar las predicciones
de cualquier compañero con exactamente la misma cuenta, y asi comparar de forma justa.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

ID, TARGET = "Id", "SalePrice"
ALIAS = ["SalePrice", "saleprice", "price", "precio", "y", "target", "prediccion", "pred"]


def _read(path: str) -> pd.DataFrame:
    """Lee CSV o Excel probando separadores y codificaciones explicitos.

    Se evita sep=None: con archivos de una sola columna el detector automatico
    llega a partir "SalePrice" usando la letra 'e' como separador.
    """
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        return df
    best = None
    for enc in ("utf-8", "latin-1"):
        for sep in (",", ";", "\t", "|"):
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if best is None or df.shape[1] > best.shape[1]:
                best = df
        if best is not None and best.shape[1] > 1:
            break
    if best is None:
        raise SystemExit(f"No se pudo leer {path}")
    best.columns = [str(c).strip() for c in best.columns]
    return best


def _price_column(df: pd.DataFrame, path: str) -> str:
    for name in ALIAS:
        if name in df.columns:
            return name
    num = df.select_dtypes(include=np.number).columns
    num = [c for c in num if c != ID]
    if len(num) == 1:
        return num[0]
    raise SystemExit(f"No encuentro la columna de precio en {path}. Columnas: {list(df.columns)}")


def score(pred_path: str, truth_path: str) -> dict:
    pred, truth = _read(pred_path), _read(truth_path)
    pc, tc = _price_column(pred, pred_path), _price_column(truth, truth_path)

    if ID in pred.columns and ID in truth.columns:
        # Unir por Id: el orden de las filas deja de importar.
        m = truth[[ID, tc]].merge(pred[[ID, pc]], on=ID, how="inner", suffixes=("_real", "_pred"))
        y = m.iloc[:, 1].to_numpy(float)
        p = m.iloc[:, 2].to_numpy(float)
        modo = f"unidas por {ID}"
        if len(m) != len(truth):
            print(f"AVISO: {len(truth) - len(m)} filas de truth no tienen prediccion.", file=sys.stderr)
    else:
        if len(pred) != len(truth):
            raise SystemExit(f"Sin columna {ID} y distinto numero de filas "
                             f"({len(pred)} vs {len(truth)}): no se pueden alinear.")
        y, p = truth[tc].to_numpy(float), pred[pc].to_numpy(float)
        modo = "alineadas por orden de fila (sin Id)"

    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.all():
        print(f"AVISO: se descartan {(~ok).sum()} filas con valores no finitos.", file=sys.stderr)
    y, p = y[ok], p[ok]

    res = {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "mae": float(np.mean(np.abs(p - y))),
        "modo": modo,
    }
    if (y > -1).all() and (p > -1).all():
        res["log_rmse"] = float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))
    return res


def report(r: dict) -> None:
    print("=" * 46)
    print(f"  RMSE      = {r['rmse']:>15,.2f}      <-- metrica del enunciado")
    if "log_rmse" in r:
        print(f"  logRMSE   = {r['log_rmse']:>15.5f}")
    print(f"  MAE       = {r['mae']:>15,.2f}")
    print(f"  n         = {r['n']:>15,}")
    print("=" * 46)
    print(f"  filas {r['modo']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RMSE entre predicciones y valores reales.")
    ap.add_argument("--pred", required=True, help="CSV con Id y precio predicho")
    ap.add_argument("--truth", required=True, help="CSV con Id y precio real")
    a = ap.parse_args()
    report(score(a.pred, a.truth))
