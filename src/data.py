"""Carga, limpieza y feature engineering del dataset Ames Housing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "SalePrice"
ID = "Id"

# Escalas ordinales (probadas y descartadas: ver iteracion 5).
_QUAL = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINAL_MAPS = {
    "ExterQual": _QUAL, "ExterCond": _QUAL, "BsmtQual": _QUAL, "BsmtCond": _QUAL,
    "HeatingQC": _QUAL, "KitchenQual": _QUAL, "FireplaceQu": _QUAL,
    "GarageQual": _QUAL, "GarageCond": _QUAL, "PoolQC": _QUAL,
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "CentralAir": {"N": 0, "Y": 1},
    "Street": {"Grvl": 0, "Pave": 1},
    "Alley": {"None": 0, "Grvl": 1, "Pave": 2},
    "Fence": {"None": 0, "MnWw": 1, "GdWo": 2, "MnPrv": 3, "GdPrv": 4},
    "Utilities": {"ELO": 0, "NoSeWa": 1, "NoSewr": 2, "AllPub": 3},
}

# En estas columnas NaN significa "la casa no tiene eso", no "dato perdido".
NA_MEANS_NONE = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType",
    "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType",
]
NA_MEANS_ZERO = [
    "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea",
]

# Precio >4 desviaciones por debajo de lo predicho por una regresion precio~GrLivArea.
# Solo para diagnostico y la ablacion A1; el modelo final los incluye.
OUTLIER_IDS = [524, 1299]
KNOWN_OUTLIER_IDS = OUTLIER_IDS   # alias retrocompatible


def _read_any(path) -> pd.DataFrame:
    """Lee CSV o Excel probando separadores y codificaciones explicitos.

    Se evita sep=None: con pocas columnas el detector automatico de pandas llega a
    elegir una letra como separador y parte los encabezados.
    """
    p = str(path)
    if p.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(p)
    best = None
    for enc in ("utf-8", "latin-1"):
        for sep in (",", ";", "\t", "|"):
            try:
                df = pd.read_csv(p, sep=sep, encoding=enc)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if best is None or df.shape[1] > best.shape[1]:
                best = df
        if best is not None and best.shape[1] > 1:
            break
    if best is None:
        raise SystemExit(f"No se pudo leer {p}")
    return best


def load_raw(path: str) -> pd.DataFrame:
    """Lee el dataset y normaliza los strings categoricos."""
    df = _read_any(path)
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.select_dtypes(include="object").columns:
        # El CSV trae valores como "'Wd Sdng'"; sin normalizar, un test sin comillas
        # caeria entero en categorias desconocidas.
        df[col] = df[col].str.strip().str.strip("'\"").str.strip()
    return df


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Limpieza y features derivadas. Los flags activan cada bloque para las iteraciones."""

    def __init__(self, domain_na=True, ordinals=True, derived=True, skew_fix=True):
        self.domain_na = domain_na
        self.ordinals = ordinals
        self.derived = derived
        self.skew_fix = skew_fix

    def fit(self, X: pd.DataFrame, y=None):
        df = self._clean(X.copy())
        self.lot_frontage_by_nb_ = (
            df.groupby("Neighborhood")["LotFrontage"].median()
            if "LotFrontage" in df and "Neighborhood" in df else pd.Series(dtype=float)
        )
        self.lot_frontage_global_ = float(df["LotFrontage"].median()) if "LotFrontage" in df else 0.0
        df = self._engineer(df)

        self.skewed_cols_ = []
        if self.skew_fix:
            num = df.select_dtypes(include=np.number)
            for col in num.columns:
                s = num[col]
                if s.min() >= 0 and s.nunique() > 2 and abs(s.skew()) > 0.75:
                    self.skewed_cols_.append(col)
        self.feature_names_ = list(self._finish(df).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._finish(self._engineer(self._clean(X.copy())))
        # Alinea columnas al esquema de fit: el test puede traer categorias nuevas.
        return df.reindex(columns=self.feature_names_)

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(columns=[c for c in (ID, TARGET) if c in df.columns])
        if "MSSubClass" in df:
            df["MSSubClass"] = df["MSSubClass"].astype(str)  # es categorica, no numerica
        if self.domain_na:
            for col in NA_MEANS_NONE:
                if col in df:
                    df[col] = df[col].fillna("None")
            for col in NA_MEANS_ZERO:
                if col in df:
                    df[col] = df[col].fillna(0)
            if "GarageYrBlt" in df:
                # Sin garaje -> se usa el año de la casa; un 0 crearia un outlier artificial.
                df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df.get("YearBuilt", 0))
                if "YrSold" in df:
                    df["GarageYrBlt"] = df["GarageYrBlt"].clip(upper=df["YrSold"])
        return df

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        if "LotFrontage" in df and hasattr(self, "lot_frontage_by_nb_"):
            fill = df["Neighborhood"].map(self.lot_frontage_by_nb_) if "Neighborhood" in df else np.nan
            df["LotFrontage"] = df["LotFrontage"].fillna(fill).fillna(self.lot_frontage_global_)

        if self.ordinals:
            for col, mapping in ORDINAL_MAPS.items():
                if col in df:
                    df[col] = df[col].map(mapping).astype(float)

        if self.derived:
            g = lambda c: df[c] if c in df else 0.0
            df["TotalSF"] = g("TotalBsmtSF") + g("1stFlrSF") + g("2ndFlrSF")
            df["TotalBath"] = g("FullBath") + 0.5 * g("HalfBath") + g("BsmtFullBath") + 0.5 * g("BsmtHalfBath")
            df["TotalPorchSF"] = (g("OpenPorchSF") + g("EnclosedPorch") + g("3SsnPorch")
                                  + g("ScreenPorch") + g("WoodDeckSF"))
            df["HouseAge"] = (g("YrSold") - g("YearBuilt")).clip(lower=0)
            df["RemodAge"] = (g("YrSold") - g("YearRemodAdd")).clip(lower=0)
            df["IsRemodeled"] = (g("YearRemodAdd") != g("YearBuilt")).astype(int)
            df["IsNew"] = (g("YrSold") == g("YearBuilt")).astype(int)
            df["HasPool"] = (g("PoolArea") > 0).astype(int)
            df["Has2ndFlr"] = (g("2ndFlrSF") > 0).astype(int)
            df["HasGarage"] = (g("GarageArea") > 0).astype(int)
            df["HasBsmt"] = (g("TotalBsmtSF") > 0).astype(int)
            df["HasFireplace"] = (g("Fireplaces") > 0).astype(int)
            df["QualxGrLiv"] = g("OverallQual") * g("GrLivArea")
            df["QualxCond"] = g("OverallQual") * g("OverallCond")
            df["QualxTotalSF"] = g("OverallQual") * df["TotalSF"]
            df["AreaPerRoom"] = g("GrLivArea") / g("TotRmsAbvGrd").replace(0, np.nan)
            df["LivAreaRatio"] = g("GrLivArea") / g("LotArea").replace(0, np.nan)
        return df

    def _finish(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in getattr(self, "skewed_cols_", []):
            if col in df:
                df[col] = np.log1p(df[col].clip(lower=0))
        num = df.select_dtypes(include=np.number).columns
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)
        return df


def make_preprocessor(min_frequency: int = 5) -> ColumnTransformer:
    """Numericas -> mediana + z-score; categoricas -> one-hot tolerante a categorias nuevas."""
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
             make_column_selector(dtype_include=np.number)),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="None")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency,
                                      sparse_output=False)),
            ]), make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(min_frequency: int = 5, **fb_kwargs) -> Pipeline:
    """Pipeline completo de preprocesamiento, compartido por entrenamiento y prediccion."""
    return Pipeline([
        ("features", FeatureBuilder(**fb_kwargs)),
        ("prep", make_preprocessor(min_frequency=min_frequency)),
    ])
