"""MLP Wide & Deep en PyTorch para regresion sobre SalePrice."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}

if DEVICE.type == "cpu":
    torch.set_num_threads(min(6, torch.get_num_threads()))


def rmse(y_true, y_pred) -> float:
    """RMSE en las unidades en que vengan los argumentos."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class MLPConfig:
    """Hiperparametros de una corrida. Los flags permiten reproducir cada iteracion."""
    hidden: tuple = (512, 256, 128)
    dropout: float = 0.2
    activation: str = "gelu"
    wide: bool = True          # camino lineal directo entrada -> salida
    batchnorm: bool = True
    lr: float = 3e-3
    weight_decay: float = 1e-2
    epochs: int = 300
    batch_size: int = 128
    loss: str = "mse"          # "mse" | "huber"
    # Peso por muestra = (y/mediana)^weight_power. Con target log, un error relativo
    # cuesta lo mismo arriba que abajo; en dolares no. weight_power=2 alinea la
    # perdida con el RMSE en dolares (metodo delta: dy ~ y * d(log y)).
    weight_power: float = 0.0
    patience: int = 80
    # EMA medida y descartada: no mejora el logRMSE (0.1285 vs 0.1291) y cuadruplica
    # el tiempo de entrenamiento. Se deja como knob para la tabla de ablaciones.
    ema_decay: float = 0.0
    log_target: bool = True
    scale_target: bool = True  # sin esto el MLP no converge (ver iteracion 1 vs 2)
    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


class TargetScaler:
    """log1p opcional + z-score del target, con limites de clip para la inversa."""

    def __init__(self, log: bool = True, scale: bool = True):
        self.log, self.scale = log, scale

    def fit(self, y: np.ndarray) -> "TargetScaler":
        y = np.asarray(y, dtype=float)
        # Se acotan las predicciones al rango plausible: una sola extrapolacion
        # descontrolada arruina el RMSE en dolares.
        self.lo_, self.hi_ = y.min() * 0.5, y.max() * 1.5
        z = np.log1p(y) if self.log else y
        self.mu_ = float(z.mean()) if self.scale else 0.0
        self.sd_ = float(z.std()) if self.scale else 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        z = np.log1p(np.asarray(y, dtype=float)) if self.log else np.asarray(y, dtype=float)
        return (z - self.mu_) / self.sd_

    def inverse(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float) * self.sd_ + self.mu_
        y = np.expm1(np.clip(z, -20, 20)) if self.log else z
        return np.clip(y, self.lo_, self.hi_)

    def state_dict(self) -> dict:
        return {"log": self.log, "scale": self.scale, "mu": self.mu_,
                "sd": self.sd_, "lo": self.lo_, "hi": self.hi_}

    @classmethod
    def from_state(cls, s: dict) -> "TargetScaler":
        ts = cls(s["log"], s["scale"])
        ts.mu_, ts.sd_, ts.lo_, ts.hi_ = s["mu"], s["sd"], s["lo"], s["hi"]
        return ts


class WideDeepMLP(nn.Module):
    """Stack denso + camino lineal directo; la salida es la suma de ambos."""

    def __init__(self, d_in: int, cfg: MLPConfig):
        super().__init__()
        act = _ACT[cfg.activation]
        layers, prev = [], d_in
        for i, h in enumerate(cfg.hidden):
            layers.append(nn.Linear(prev, h))
            if cfg.batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act())
            if cfg.dropout > 0:
                # Menos dropout conforme se avanza: las capas finales ya son estrechas.
                layers.append(nn.Dropout(cfg.dropout / (i + 1)))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.deep = nn.Sequential(*layers)
        self.wide = nn.Linear(d_in, 1) if cfg.wide else None

    def forward(self, x):
        out = self.deep(x)
        return out + self.wide(x) if self.wide is not None else out


class MLPRegressor:
    """Envuelve entrenamiento, early stopping, EMA y prediccion en dolares."""

    def __init__(self, cfg: MLPConfig | None = None):
        self.cfg = cfg or MLPConfig()
        self.history_: list[dict] = []

    def fit(self, X, y, X_val=None, y_val=None) -> "MLPRegressor":
        cfg = self.cfg
        set_seed(cfg.seed)
        self.scaler_ = TargetScaler(cfg.log_target, cfg.scale_target).fit(y)
        self.d_in_ = X.shape[1]

        Xt = torch.tensor(np.asarray(X), dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(self.scaler_.transform(y), dtype=torch.float32, device=DEVICE).view(-1, 1)
        w = np.asarray(y, dtype=float) / np.median(y)
        w = w ** cfg.weight_power
        wt = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE).view(-1, 1)
        has_val = X_val is not None and y_val is not None
        if has_val:
            Xv = torch.tensor(np.asarray(X_val), dtype=torch.float32, device=DEVICE)
            zv = self.scaler_.transform(y_val)

        model = WideDeepMLP(self.d_in_, cfg).to(DEVICE)
        use_ema = cfg.ema_decay > 0
        if use_ema:
            ema = copy.deepcopy(model)
            for p in ema.parameters():
                p.requires_grad_(False)
        # Sin EMA se evalua el modelo directamente y se ahorra una copia por paso.
        evaluated = ema if use_ema else model

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = max(1, int(np.ceil(len(Xt) / cfg.batch_size))) * cfg.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
        lossf = self._weighted_loss(cfg.loss)

        best, best_state, bad = np.inf, None, 0
        for epoch in range(cfg.epochs):
            model.train()
            perm = torch.randperm(len(Xt), device=DEVICE)
            for i in range(0, len(Xt), cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                if len(idx) < 2:
                    continue  # BatchNorm requiere al menos 2 muestras
                opt.zero_grad()
                lossf(model(Xt[idx]), yt[idx], wt[idx]).backward()
                opt.step()
                sched.step()
                if use_ema:
                    self._update_ema(ema, model, cfg.ema_decay)

            pz_tr = self._raw_predict(evaluated, Xt)
            row = {"epoch": epoch,
                   "train_rmse_z": rmse(yt.cpu().numpy().ravel(), pz_tr),
                   "train_rmse_usd": rmse(y, self.scaler_.inverse(pz_tr))}
            if has_val:
                pz = self._raw_predict(evaluated, Xv)
                # Se selecciona por logRMSE, no por dolares: el RMSE en dolares varia
                # +-$5k solo por como caiga el split, asi que seleccionar por el es
                # ajustar a ruido. El logRMSE es estable entre splits.
                row["val_rmse_z"] = va = rmse(zv, pz)
                row["val_rmse_usd"] = rmse(y_val, self.scaler_.inverse(pz))
                if va < best - 1e-5:
                    best, bad = va, 0
                    best_state = copy.deepcopy(evaluated.state_dict())
                else:
                    bad += 1
            self.history_.append(row)
            if has_val and bad >= cfg.patience:
                break

        if best_state is not None:
            evaluated.load_state_dict(best_state)
        self.model_ = evaluated.eval()
        self.best_epoch_ = (int(np.argmin([h["val_rmse_z"] for h in self.history_]))
                            if has_val else len(self.history_) - 1)
        return self

    @staticmethod
    def _weighted_loss(kind: str):
        def fn(pred, target, w):
            d = pred - target
            per = d.pow(2) if kind == "mse" else torch.where(
                d.abs() < 1.0, 0.5 * d.pow(2), d.abs() - 0.5)
            return (w * per).mean()
        return fn

    def predict(self, X) -> np.ndarray:
        """Predicciones en dolares, ya acotadas al rango plausible."""
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32, device=DEVICE)
        return self.scaler_.inverse(self._raw_predict(self.model_, Xt))

    def predict_transformed(self, X) -> np.ndarray:
        """Prediccion en espacio log (sin destransformar): comparable entre folds con mu/sd distintos."""
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32, device=DEVICE)
        return self._raw_predict(self.model_, Xt) * self.scaler_.sd_ + self.scaler_.mu_

    @staticmethod
    def _raw_predict(model, Xt) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return model(Xt).cpu().numpy().ravel()

    @staticmethod
    def _update_ema(ema, model, decay: float) -> None:
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1 - decay)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)  # las estadisticas de BatchNorm se copian tal cual

    def state_dict(self) -> dict:
        return {"cfg": self.cfg.to_dict(), "d_in": self.d_in_,
                "scaler": self.scaler_.state_dict(), "weights": self.model_.state_dict()}

    @classmethod
    def from_state(cls, s: dict) -> "MLPRegressor":
        cfg = MLPConfig(**{**s["cfg"], "hidden": tuple(s["cfg"]["hidden"])})
        obj = cls(cfg)
        obj.d_in_ = s["d_in"]
        obj.scaler_ = TargetScaler.from_state(s["scaler"])
        obj.model_ = WideDeepMLP(obj.d_in_, cfg).to(DEVICE)
        obj.model_.load_state_dict(s["weights"])
        obj.model_.eval()
        return obj
