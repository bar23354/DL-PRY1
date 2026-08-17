# Proyecto #1 — Competencia de Modelación (CC3092 Deep Learning)

Roberto Barreda #23354

MLP en PyTorch para predecir `SalePrice`. Métrica: RMSE.

## Uso

```bash
pip install -r requirements.txt
```

```bash
python main.py
```

Corre EDA, iteraciones, búsqueda de hiperparámetros y entrena el modelo final (~15 min).

```bash
python predict.py --test data/test.csv
```

Genera `outputs/predictions.csv` con columnas `Id,SalePrice`. Si el archivo incluye
`SalePrice`, reporta el RMSE. Si los precios reales vienen aparte, usar `--truth`.

```bash
python score.py --pred predictions.csv --truth respuestas.csv
```

Calcula el RMSE uniendo por `Id`. No depende del modelo.

## Estructura

| Archivo | Rol |
|---|---|
| `src/data.py` | Limpieza, features y preprocesador |
| `src/model.py` | MLP y rutina de entrenamiento |
| `src/experiments.py` | Iteraciones y ablaciones |
| `src/plots.py` | Figuras |
| `artifacts/` | Modelo y preprocesador entrenados |
| `outputs/` | Tablas, métricas y figuras |

## Modelo final

MLP `256-256-128-64` con camino lineal directo, target `log1p` estandarizado, AdamW con
OneCycleLR, BatchNorm, dropout 0.2, weight decay 1e-2 y early stopping.

RMSE en validación cruzada: **$28,042 ± 599**.
