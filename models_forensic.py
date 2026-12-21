#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
models_forensic.py - Zoo de modelos predictivos + walk-forward sin fuga + evaluación + Honesty Gate.

Interfaz de todo modelo:   m.fit(F, S, Y)      F:(n,d) rasgos, S:(n,) sesión (int), Y:(n,K) binario
                           m.predict(F, S) -> (m,K) probabilidades marginales por salida
Los rasgos de la fila i se calculan SOLO con sorteos < i (ver construir_dataset); la fila extra N sirve para
predecir el siguiente sorteo. Nada de esto puede "ganar" a un generador justo: el zoo existe para medirlo.

Diseño de rasgos F por fila:  [f10 | f50 | f200 | gap | last | trend | seq(L sorteos previos)]  (cada bloque K)
"""
import os
import math
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

import audit_db
import games_spec as gs

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    import statsmodels.api as _sm  # noqa: F401
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX
except Exception:
    _SARIMAX = None
try:
    import xgboost as _xgb
except Exception:
    _xgb = None
try:
    import tensorflow as _tf
except Exception:
    _tf = None
try:
    import torch as _pt
except Exception:
    _pt = None
import features_avanzadas as fa
import gpu_utils as gu

L_SEQ = 8
VENT = (10, 50, 200)
AVANZADAS = False          # True: construir_dataset agrega el bloque `ext` (features_avanzadas) al final de F
_GESTOR = None             # GestorDispositivo compartido por los modelos PyTorch (ver fijar_gestor)


def activar_avanzadas(v=True):
    """Activa/desactiva el bloque de características avanzadas en construir_dataset (global del proceso)."""
    global AVANZADAS
    AVANZADAS = bool(v)


def fijar_gestor(g):
    global _GESTOR
    _GESTOR = g


def _gestor():
    global _GESTOR
    if _GESTOR is None:
        _GESTOR = gu.GestorDispositivo("auto")
    return _GESTOR


# ----------------------------------------------------------------------------------------------
# Dataset sin fuga
# ----------------------------------------------------------------------------------------------
def layout(K):
    """Slices de cada bloque dentro de F."""
    b = {}
    pos = 0
    for nom in ("f10", "f50", "f200", "gap", "last"):
        b[nom] = slice(pos, pos + K)
        pos += K
    b["trend"] = slice(pos, pos + 1)
    pos += 1
    b["seq"] = slice(pos, pos + L_SEQ * K)
    b["dim"] = pos + L_SEQ * K
    return b


def construir_dataset(Y, S, sp, avanzadas=None):
    """
    Y:(N,K) sorteos observados, S:(N,) sesión del sorteo i; la sesión del siguiente sorteo se infiere
    (cíclica) para la fila extra. Devuelve dict(F:(N+1,d), S:(N+1,), Y:(N,K), L:layout).
    F[i] usa SOLO Y[:i]. F[N] usa toda la historia (predicción del sorteo N+1).
    """
    sp = gs.spec(sp)
    N, K = Y.shape
    p0 = sp.p0
    lay = layout(K)
    F = np.zeros((N + 1, lay["dim"]))
    C = np.vstack([np.zeros((1, K)), np.cumsum(Y, axis=0)])
    for nom, w in zip(("f10", "f50", "f200"), VENT):
        for i in range(N + 1):
            lo = max(0, i - w)
            F[i, lay[nom]] = (C[i] - C[lo]) / (i - lo) if i > lo else p0
    last_seen = np.full(K, -1.0)
    for i in range(N + 1):
        F[i, lay["gap"]] = np.log1p(i - last_seen - 1) if i > 0 else 0.0
        if i < N:
            last_seen[Y[i] > 0] = i
    F[1:, lay["last"]] = Y
    F[:, lay["trend"]] = (np.arange(N + 1) / max(N, 1))[:, None]
    for l in range(1, L_SEQ + 1):
        blk = slice(lay["seq"].start + (l - 1) * K, lay["seq"].start + l * K)
        F[l:, blk] = Y[:N + 1 - l] if l <= N else 0
    ns = len(sp.sesiones)
    s_next = (int(S[-1]) + 1) % ns if ns > 1 else 0
    if AVANZADAS if avanzadas is None else avanzadas:
        # bloque `ext` al FINAL de F: no altera los slices de los demás modelos; fila i usa SOLO Y[:i]
        Xe, nom_e, grp_e = fa.matriz_avanzada(Y, sp)
        lay = dict(lay)
        lay["ext"] = slice(F.shape[1], F.shape[1] + Xe.shape[1])
        lay["ext_nombres"] = nom_e
        lay["ext_grupos"] = grp_e
        F = np.hstack([F, Xe])
    return {"F": F, "S": np.r_[S, s_next].astype(int), "Y": Y, "L": lay, "K": K}


def _norm_rows(P, sp, iters=40):
    """
    Proyecta cada fila a probabilidades marginales válidas: suma n (subset) o 1 por posición (posicional) y, a la
    vez, cada salida dentro de [0.25*p0, 4*p0] (ningún modelo puede afirmar certeza sobre una lotería).
    Proyección alternada recorte <-> normalización (el conjunto es factible: 0.25 n <= n <= 4 n).
    """
    sp = gs.spec(sp)
    lo, hi = 0.25 * sp.p0, min(4 * sp.p0, 0.95)
    P = np.nan_to_num(np.asarray(P, float), nan=sp.p0)
    shape = P.shape
    for _ in range(iters):
        P = np.clip(P, lo, hi)
        if sp.tipo == "subset":
            P = P / P.sum(1, keepdims=True) * sp.n
        else:
            B = P.reshape(len(P), sp.n, sp.V)
            P = (B / B.sum(2, keepdims=True)).reshape(shape)
    return np.clip(P, lo * 0.999, hi * 1.001)


# ----------------------------------------------------------------------------------------------
# Base
# ----------------------------------------------------------------------------------------------
class Modelo:
    nombre = "base"
    requiere = None          # texto con la dependencia opcional, si aplica
    disponible = True
    estocastico = False      # True si el resultado depende de la semilla (se repite con semillas>1)

    def __init__(self, sp, seed=0):
        self.sp = gs.spec(sp)
        self.seed = int(seed)
        self.K = self.sp.K
        self.p0 = self.sp.p0
        self.lay = layout(self.K)

    def fit(self, F, S, Y):
        return self

    def predict(self, F, S):
        return np.full((len(F), self.K), self.p0)

    def blk(self, F, nom):
        return F[:, self.lay[nom]]


class Uniforme(Modelo):
    nombre = "Uniforme"


class Frecuencia(Modelo):
    nombre = "Frecuencia"

    def fit(self, F, S, Y):
        self.p = (Y.sum(0) + 5 * self.p0) / (len(Y) + 5)
        return self

    def predict(self, F, S):
        return np.tile(self.p, (len(F), 1))


class Frec_EWM(Modelo):
    nombre = "Frec_EWM"

    def fit(self, F, S, Y, halflife=100):
        w = 0.5 ** (np.arange(len(Y))[::-1] / halflife)
        self.p = (w @ Y + 5 * self.p0) / (w.sum() + 5)
        return self

    def predict(self, F, S):
        return np.tile(self.p, (len(F), 1))


class Markov(Modelo):
    nombre = "Markov"

    def fit(self, F, S, Y):
        last = self.blk(F, "last")[1:]
        y = Y[1:]
        a = 20.0
        num = last.T @ y
        den = last.sum(0)[:, None]
        self.T = (num + a * self.p0) / (den + a)
        return self

    def predict(self, F, S):
        last = self.blk(F, "last")
        return (last @ self.T) / np.clip(last.sum(1, keepdims=True), 1, None)


class NaiveBayes_Forensic(Modelo):
    nombre = "NaiveBayes_Forensic"

    def fit(self, F, S, Y):
        last = self.blk(F, "last")[1:]
        y = Y[1:]
        a = 2.0
        n1 = y.sum(0)[:, None]
        n0 = (1 - y).sum(0)[:, None]
        Q1 = (y.T @ last + a * self.p0) / (n1 + a)
        Q0 = ((1 - y).T @ last + a * self.p0) / (n0 + a)
        self.w1 = np.log(Q1 / Q0)
        self.w0 = np.log((1 - Q1) / (1 - Q0))
        pi = (y.sum(0) + 1) / (len(y) + 2)
        self.lo = np.log(pi / (1 - pi))
        return self

    def predict(self, F, S):
        last = self.blk(F, "last")
        z = self.lo + last @ self.w1.T + (1 - last) @ self.w0.T
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Shrink_Frec(Modelo):
    nombre = "Shrink_Frec"

    def fit(self, F, S, Y):
        f = self.blk(F, "f200")
        x, y = (f - self.p0).ravel(), (Y - self.p0).ravel()
        self.lam = float(np.clip((x @ y) / max(x @ x, 1e-12), 0, 1))
        return self

    def predict(self, F, S):
        return self.p0 + self.lam * (self.blk(F, "f200") - self.p0)


class Hazard_Atraso(Modelo):
    nombre = "Hazard_Atraso"
    BINS = np.array([0, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.2, 99.0])  # en log1p(gap)

    def fit(self, F, S, Y):
        g = np.digitize(self.blk(F, "gap").ravel(), self.BINS) - 1
        y = Y.ravel()
        nb = len(self.BINS)
        self.h = np.array([(y[g == b].sum() + 10 * self.p0) / ((g == b).sum() + 10) for b in range(nb)])
        return self

    def predict(self, F, S):
        g = np.digitize(self.blk(F, "gap"), self.BINS) - 1
        return self.h[np.clip(g, 0, len(self.h) - 1)]


class Analogos_kNN(Modelo):
    nombre = "Analogos_kNN"

    def fit(self, F, S, Y, k=100):
        from sklearn.neighbors import NearestNeighbors
        X = np.hstack([self.blk(F, "f10"), self.blk(F, "f50")])
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        self.k = min(k, len(X))
        self.nn = NearestNeighbors(n_neighbors=self.k).fit((X - self.mu) / self.sd)
        self.Y = Y
        return self

    def predict(self, F, S):
        X = np.hstack([self.blk(F, "f10"), self.blk(F, "f50")])
        idx = self.nn.kneighbors((X - self.mu) / self.sd, return_distance=False)
        return self.Y[idx].mean(1)


def _sesiones_onehot(sp, S):
    """Columnas indicadoras de sesión intradía (S == 1 .. n_sesiones-1; la sesión 0 es la referencia)."""
    ns = len(sp.sesiones)
    if ns <= 1 or S is None:
        return np.zeros((0 if S is None else len(S), 0))
    S = np.asarray(S).astype(int)
    return np.column_stack([(S == k).astype(float) for k in range(1, ns)])


def _X_red(m, F, S=None):
    """Matriz de rasgos reducida: frecuencias recientes (f10,f50), último resultado, atraso (gap), tendencia y,
    si el juego tiene varias sesiones intradía, indicadores one-hot de sesión (S==1..ns-1). Solo usa información
    disponible antes del sorteo (la sesión de un sorteo es conocida de antemano por el calendario)."""
    bloques = [m.blk(F, "f10"), m.blk(F, "f50"), m.blk(F, "last"), m.blk(F, "gap"), m.blk(F, "trend")]
    if S is not None and len(m.sp.sesiones) > 1:
        bloques.append(_sesiones_onehot(m.sp, S))
    return np.hstack(bloques)


def _X_ext(m, F, S=None):
    """`_X_red` + (si el dataset se construyó con avanzadas) el bloque `ext` de features_avanzadas."""
    X = _X_red(m, F, S)
    if F.shape[1] > m.lay["dim"]:
        X = np.hstack([X, F[:, m.lay["dim"]:]])
    return X


def nombres_rasgos(sp):
    """Nombres de las columnas de `_X_red`, en el mismo orden, y su grupo semántico."""
    sp = gs.spec(sp)

    def etq(k):
        if sp.tipo == "subset":
            return str(sp.vmin + k)
        return f"P{k // sp.V + 1}-{sp.vmin + k % sp.V}"
    nom, grp = [], []
    for pref, g in (("f10", "frecuencia reciente (10)"), ("f50", "frecuencia reciente (50)"),
                    ("last", "último sorteo (lag 1)"), ("gap", "atraso (gap)")):
        for k in range(sp.K):
            nom.append(f"{pref}[{etq(k)}]")
            grp.append(g)
    nom.append("trend")
    grp.append("tendencia")
    if len(sp.sesiones) > 1:
        for k in range(1, len(sp.sesiones)):
            nom.append(f"sesion={sp.sesiones[k]}")
            grp.append("sesión intradía")
    return nom, grp


IMPORTANCIAS_SOPORTADAS = ("Ridge", "Lasso", "LogReg", "LogReg_L1", "RandomForest_Calibrated",
                           "ExtraTrees_Calibrated", "GradBoost", "XGBoost")


def extraer_importancias(modelo, sp, top=15):
    """
    Importancia por rasgo de un modelo YA AJUSTADO (Ridge, Lasso, LogReg, LogReg_L1, RandomForest_Calibrated,
    ExtraTrees_Calibrated, GradBoost, XGBoost). Devuelve DataFrame [rasgo, grupo, importancia, importancia_rel]
    ordenado descendente (importancia_rel suma 1 sobre TODOS los rasgos) con los `top` primeros; el atributo
    .attrs['por_grupo'] trae la suma por grupo (frecuencias, atraso, sesión, tendencia...).
    - lineales: media sobre salidas de |coeficiente| con rasgos estandarizados;
    - árboles/boosting con feature_importances_: media sobre salidas;
    - GradBoost (sin feature_importances_): importancia por permutación (caída de log-loss) sobre una muestra.
    """
    sp = gs.spec(sp)
    nom, grp = nombres_rasgos(sp)
    d = len(nom)
    nm = getattr(modelo, "nombre", type(modelo).__name__)
    if nm not in IMPORTANCIAS_SOPORTADAS:
        raise ValueError(f"{nm}: no soportado. Soportados: {', '.join(IMPORTANCIAS_SOPORTADAS)}")
    imp = np.zeros(d)
    if nm in ("Ridge", "Lasso"):
        imp = np.abs(np.atleast_2d(modelo.m.coef_)).mean(0)
    elif nm in ("LogReg", "LogReg_L1"):
        cs = [np.abs(m.coef_[0]) for m in modelo.ms if not isinstance(m, float)]
        imp = np.mean(cs, 0) if cs else imp
    elif nm in ("RandomForest_Calibrated", "ExtraTrees_Calibrated"):
        imp = np.asarray(modelo.m.feature_importances_, float)   # lam (calibración OOB) va aparte en attrs
    elif nm == "XGBoost":
        cs = [np.asarray(m.feature_importances_, float) for m in modelo.ms if not isinstance(m, float)]
        imp = np.mean(cs, 0) if cs else imp
    elif nm == "GradBoost":
        from sklearn.inspection import permutation_importance
        Xs, Ys = modelo._muestra
        vivos = [k for k, m in enumerate(modelo.ms) if not isinstance(m, float)]
        vivos = sorted(vivos, key=lambda k: -Ys[:, k].var())[:8]
        acc = np.zeros(d)
        for k in vivos:
            r = permutation_importance(modelo.ms[k], Xs, Ys[:, k], scoring="neg_log_loss", n_repeats=2,
                                       random_state=modelo.seed)
            acc += np.clip(r.importances_mean, 0, None)
        imp = acc / max(1, len(vivos))
    imp = np.asarray(imp, float)
    if len(imp) != d:
        raise ValueError(f"{nm}: {len(imp)} importancias para {d} rasgos (¿modelo ajustado con otra matriz?)")
    tot = imp.sum()
    df = pd.DataFrame({"rasgo": nom, "grupo": grp, "importancia": imp,
                       "importancia_rel": imp / tot if tot > 0 else np.zeros(d)})
    por_grupo = df.groupby("grupo")["importancia_rel"].sum().sort_values(ascending=False)
    out = df.sort_values("importancia", ascending=False).head(top).reset_index(drop=True)
    out.attrs["por_grupo"] = por_grupo
    out.attrs["lam_calibracion"] = getattr(modelo, "lam", None)
    return out


def ajustar_final(draws, sp, nombre, seed=0, ventana=1500):
    """Ajusta el modelo `nombre` con TODA la historia (hasta el sorteo N) y devuelve (modelo, F_next, S_next):
    el vector de rasgos de N+1 listo para `modelo.predict`."""
    sp = gs.spec(sp)
    cls = next(c for c in ZOO if c.nombre == nombre)
    if not cls.disponible:
        raise RuntimeError(f"{nombre}: requiere {cls.requiere} (no instalado)")
    Y = gs.indicadores(draws, sp)
    S = gs.sesion_codes(draws, sp)
    ds = construir_dataset(Y, S, sp)
    N = len(Y)
    lo = max(0, N - int(ventana))
    m = cls(sp, seed=seed).fit(ds["F"][lo:N], ds["S"][lo:N], Y[lo:N])
    return m, ds["F"][N:N + 1], ds["S"][N:N + 1]


class LogReg(Modelo):
    nombre = "LogReg"
    PEN = "l2"

    def fit(self, F, S, Y):
        from sklearn.linear_model import LogisticRegression
        X = _X_red(self, F, S)
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        Z = (X - self.mu) / self.sd
        self.ms = []
        for k in range(self.K):
            y = Y[:, k]
            if y.min() == y.max():
                self.ms.append(float(y[0]))
                continue
            kw = dict(C=0.05, solver="liblinear", penalty=self.PEN, max_iter=200)
            with warnings.catch_warnings():
                # sklearn>=1.8 depreca `penalty` (se mantiene por compatibilidad con versiones anteriores)
                warnings.filterwarnings("ignore", message=".*penalty.*", category=UserWarning)
                warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)
                self.ms.append(LogisticRegression(**kw).fit(Z, y))
        return self

    def predict(self, F, S):
        Z = (_X_red(self, F, S) - self.mu) / self.sd
        out = np.empty((len(F), self.K))
        for k, m in enumerate(self.ms):
            out[:, k] = m if isinstance(m, float) else m.predict_proba(Z)[:, 1]
        return out


class LogReg_L1(LogReg):
    nombre = "LogReg_L1"
    PEN = "l1"


class Ridge(Modelo):
    nombre = "Ridge"

    def fit(self, F, S, Y):
        from sklearn.linear_model import RidgeCV
        X = _X_red(self, F, S)
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        self.m = RidgeCV(alphas=(2000.0, 10000.0, 50000.0, 200000.0, 1000000.0, 5000000.0)).fit((X - self.mu) / self.sd, Y)
        return self

    def predict(self, F, S):
        return self.m.predict((_X_red(self, F, S) - self.mu) / self.sd)


class Lasso(Modelo):
    nombre = "Lasso"

    def fit(self, F, S, Y):
        from sklearn.linear_model import Lasso as La
        X = _X_red(self, F, S)
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        self.m = La(alpha=0.01, max_iter=2000).fit((X - self.mu) / self.sd, Y)
        return self

    def predict(self, F, S):
        return self.m.predict((_X_red(self, F, S) - self.mu) / self.sd)


class Poly_Drift(Modelo):
    nombre = "Poly_Drift"

    def fit(self, F, S, Y, grado=2, ventana=1500):
        t = self.blk(F, "trend")[-ventana:, 0]
        self.t0 = t.mean()
        V = np.vander(t - self.t0, grado + 1)
        self.coef, *_ = np.linalg.lstsq(V, Y[-ventana:], rcond=None)
        self.g = grado
        self.base = Y[-ventana:].mean(0)
        return self

    def predict(self, F, S):
        t = self.blk(F, "trend")[:, 0]
        # extrapolación amortiguada: media + 0.5 * (ajuste - media)
        return self.base + 0.5 * (np.vander(t - self.t0, self.g + 1) @ self.coef - self.base)


class DecisionTree_Rules(Modelo):
    nombre = "DecisionTree_Rules"

    def fit(self, F, S, Y):
        from sklearn.tree import DecisionTreeRegressor
        self.m = DecisionTreeRegressor(max_depth=3, min_samples_leaf=50, random_state=0).fit(_X_red(self, F, S), Y)
        return self

    def predict(self, F, S):
        return self.m.predict(_X_red(self, F, S))


class _ArbolCalibrado(Modelo):
    estocastico = True
    CLS = None

    def fit(self, F, S, Y):
        from sklearn import ensemble
        X = _X_red(self, F, S)
        m = getattr(ensemble, self.CLS)(n_estimators=100, max_depth=4, min_samples_leaf=30, bootstrap=True,
                                        oob_score=True, n_jobs=(1 if os.environ.get('LOTTERY_EN_PARALELO') else -1), random_state=self.seed).fit(X, Y)
        oob = m.oob_prediction_
        x, y = (oob - self.p0).ravel(), (Y - self.p0).ravel()
        ok = np.isfinite(x)
        self.lam = float(np.clip((x[ok] @ y[ok]) / max(x[ok] @ x[ok], 1e-12), 0, 1))  # calibración OOB
        self.m = m
        return self

    def predict(self, F, S):
        return self.p0 + self.lam * (self.m.predict(_X_red(self, F, S)) - self.p0)


class RandomForest_Calibrated(_ArbolCalibrado):
    nombre = "RandomForest_Calibrated"
    CLS = "RandomForestRegressor"


class ExtraTrees_Calibrated(_ArbolCalibrado):
    nombre = "ExtraTrees_Calibrated"
    CLS = "ExtraTreesRegressor"


class GradBoost(Modelo):
    estocastico = True
    nombre = "GradBoost"

    def fit(self, F, S, Y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = _X_red(self, F, S)
        self.ms = []
        for k in range(self.K):
            y = Y[:, k]
            if y.min() == y.max():
                self.ms.append(float(y[0]))
                continue
            self.ms.append(HistGradientBoostingClassifier(max_iter=25, max_depth=2, learning_rate=0.05,
                                                          min_samples_leaf=40, random_state=self.seed).fit(X, y))
        self._muestra = (X[-400:], Y[-400:])
        return self

    def predict(self, F, S):
        X = _X_red(self, F, S)
        return np.column_stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                                for m in self.ms])


class XGBoost(Modelo):
    estocastico = True
    nombre = "XGBoost"
    requiere = "xgboost"
    disponible = _xgb is not None

    def fit(self, F, S, Y):
        X = _X_red(self, F, S)
        self.ms = []
        for k in range(self.K):
            y = Y[:, k]
            if y.min() == y.max():
                self.ms.append(float(y[0]))
                continue
            self.ms.append(_xgb.XGBClassifier(n_estimators=40, max_depth=2, learning_rate=0.05, subsample=0.8,
                                              verbosity=0, random_state=self.seed).fit(X, y))
        return self

    def predict(self, F, S):
        X = _X_red(self, F, S)
        return np.column_stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                                for m in self.ms])


class _Regimen(Modelo):
    """Regímenes por agrupamiento: media de Y por cluster; se predice con el cluster del rasgo actual."""
    estocastico = True
    NC = 4

    def _cluster(self, X):
        raise NotImplementedError

    def fit(self, F, S, Y):
        X = self.blk(F, "f50")
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        lab = self._ajustar((X - self.mu) / self.sd)
        self.med = np.vstack([(Y[lab == c].sum(0) + 20 * self.p0) / ((lab == c).sum() + 20) for c in range(self.NC)])
        return self

    def predict(self, F, S):
        return self._asignar((self.blk(F, "f50") - self.mu) / self.sd)


class KMeans_regimen(_Regimen):
    nombre = "KMeans_regimen"

    def _ajustar(self, Z):
        from sklearn.cluster import KMeans
        self.km = KMeans(self.NC, n_init=3, random_state=self.seed).fit(Z)
        return self.km.labels_

    def _asignar(self, Z):
        return self.med[self.km.predict(Z)]


class GMM_Regime(_Regimen):
    nombre = "GMM_Regime"
    NC = 3

    def _ajustar(self, Z):
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        self.pca = PCA(5, random_state=self.seed).fit(Z)
        self.gm = GaussianMixture(self.NC, random_state=self.seed, reg_covar=1e-3).fit(self.pca.transform(Z))
        return self.gm.predict(self.pca.transform(Z))

    def _asignar(self, Z):
        return self.gm.predict_proba(self.pca.transform(Z)) @ self.med


class Agglomerative_Regime(_Regimen):
    nombre = "Agglomerative_Regime"

    def _ajustar(self, Z):
        from sklearn.cluster import AgglomerativeClustering
        idx = np.random.default_rng(self.seed).choice(len(Z), min(len(Z), 1500), replace=False)
        lab = AgglomerativeClustering(self.NC).fit_predict(Z[idx])
        self.cent = np.vstack([Z[idx][lab == c].mean(0) for c in range(self.NC)])
        return ((Z[:, None, :] - self.cent[None]) ** 2).sum(-1).argmin(1)

    def _asignar(self, Z):
        return self.med[((Z[:, None, :] - self.cent[None]) ** 2).sum(-1).argmin(1)]


class AR_lags(Modelo):
    nombre = "AR_lags"

    def fit(self, F, S, Y):
        self.b = np.zeros((self.K, 4))
        for k in range(self.K):
            X = np.column_stack([np.ones(len(F)), self.blk(F, "last")[:, k], self.blk(F, "f10")[:, k],
                                 self.blk(F, "f50")[:, k]])
            A = X.T @ X + 50 * np.diag([0, 1, 1, 1])
            self.b[k] = np.linalg.solve(A, X.T @ Y[:, k])
        return self

    def predict(self, F, S):
        out = np.empty((len(F), self.K))
        for k in range(self.K):
            X = np.column_stack([np.ones(len(F)), self.blk(F, "last")[:, k], self.blk(F, "f10")[:, k],
                                 self.blk(F, "f50")[:, k]])
            out[:, k] = X @ self.b[k]
        return out


class VAR_Chambers(Modelo):
    nombre = "VAR_Chambers"

    def fit(self, F, S, Y, r=5):
        self.mu = Y.mean(0)
        U, s, Vt = np.linalg.svd(Y - self.mu, full_matrices=False)
        self.Vr = Vt[:r].T
        Z = (Y - self.mu) @ self.Vr
        Zl = (self.blk(F, "last") - self.mu) @ self.Vr
        self.A = np.linalg.solve(Zl.T @ Zl + 10 * np.eye(r), Zl.T @ Z)
        return self

    def predict(self, F, S):
        Zl = (self.blk(F, "last") - self.mu) @ self.Vr
        return self.mu + (Zl @ self.A) @ self.Vr.T


class HoltWinters_Drift(Modelo):
    nombre = "HoltWinters_Drift"

    def fit(self, F, S, Y, a=0.02, b=0.002):
        lvl, tr = Y[:50].mean(0), np.zeros(self.K)
        for y in Y[50:]:
            prev = lvl
            lvl = a * y + (1 - a) * (lvl + tr)
            tr = b * (lvl - prev) + (1 - b) * tr
        self.p = lvl + tr
        return self

    def predict(self, F, S):
        return np.tile(self.p, (len(F), 1))


class SARIMAX_Session(Modelo):
    nombre = "SARIMAX_Session"
    requiere = "statsmodels"
    disponible = _SARIMAX is not None

    def fit(self, F, S, Y):
        self.mu = Y.mean(0)
        U, s, Vt = np.linalg.svd(Y - self.mu, full_matrices=False)
        self.v = Vt[0]
        pc = (Y - self.mu) @ self.v
        P = max(2, len(self.sp.sesiones))
        res = _SARIMAX(pc, order=(1, 0, 0), seasonal_order=(1, 0, 0, P)).fit(disp=False, maxiter=50)
        self.f = float(res.forecast(1)[0])
        return self

    def predict(self, F, S):
        return np.tile(self.mu + self.f * self.v, (len(F), 1))


class MLP(Modelo):
    estocastico = True
    nombre = "MLP"

    def fit(self, F, S, Y):
        from sklearn.neural_network import MLPRegressor
        X = _X_red(self, F, S)
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        self.m = MLPRegressor(hidden_layer_sizes=(32,), alpha=10.0, early_stopping=True, max_iter=100,
                              random_state=self.seed).fit((X - self.mu) / self.sd, Y)
        return self

    def predict(self, F, S):
        return self.m.predict((_X_red(self, F, S) - self.mu) / self.sd)


class _KerasSeq(Modelo):
    estocastico = True
    requiere = "tensorflow"
    disponible = _tf is not None
    TIPO = "lstm"

    def _red(self):
        L = _tf.keras.layers
        i = _tf.keras.Input((L_SEQ, self.K))
        if self.TIPO == "lstm":
            h = L.LSTM(16)(i)
        elif self.TIPO == "gru":
            h = L.GRU(16)(i)
        elif self.TIPO == "cnn":
            h = L.GlobalAveragePooling1D()(L.Conv1D(16, 3, activation="relu")(i))
        else:
            a = L.MultiHeadAttention(2, 8)(i, i)
            h = L.GlobalAveragePooling1D()(L.LayerNormalization()(a + i))
        o = L.Dense(self.K, activation="sigmoid")(L.Dropout(0.3)(h))
        m = _tf.keras.Model(i, o)
        m.compile("adam", "binary_crossentropy")
        return m

    def _seq(self, F):
        return F[:, self.lay["seq"]].reshape(len(F), L_SEQ, self.K)

    def fit(self, F, S, Y):
        _tf.random.set_seed(self.seed)
        self.m = self._red()
        self.m.fit(self._seq(F), Y, epochs=8, batch_size=64, verbose=0)
        return self

    def predict(self, F, S):
        return self.m.predict(self._seq(F), verbose=0)


class LSTM(_KerasSeq):
    nombre, TIPO = "LSTM", "lstm"


class GRU(_KerasSeq):
    nombre, TIPO = "GRU", "gru"


class CNN1D(_KerasSeq):
    nombre, TIPO = "CNN1D", "cnn"


class Transformer(_KerasSeq):
    nombre, TIPO = "Transformer", "transformer"


class Kalman_Drift(Modelo):
    nombre = "Kalman_Drift"

    def fit(self, F, S, Y, q=1e-5):
        r = self.p0 * (1 - self.p0)
        x, P = Y[:50].mean(0), np.full(self.K, 1e-3)
        for y in Y[50:]:
            P = P + q
            G = P / (P + r)
            x = x + G * (y - x)
            P = (1 - G) * P
        self.x = x
        return self

    def predict(self, F, S):
        return np.tile(self.x, (len(F), 1))


class HMM_Regime(Modelo):
    """HMM de 2 estados con emisiones Bernoulli independientes por salida (EM / Baum-Welch)."""
    estocastico = True
    nombre = "HMM_Regime"

    def fit(self, F, S, Y, iters=12, cap=1000):
        Yc = Y[-cap:]
        T = len(Yc)
        rng = np.random.default_rng(self.seed)
        e = np.clip(self.p0 + 0.02 * rng.standard_normal((2, self.K)), 0.01, 0.99)
        A = np.array([[0.95, 0.05], [0.05, 0.95]])
        pi = np.array([0.5, 0.5])
        for _ in range(iters):
            lb = np.stack([Yc @ np.log(e[s]) + (1 - Yc) @ np.log(1 - e[s]) for s in range(2)], 1)
            B = np.exp(lb - lb.max(1, keepdims=True))
            al = np.zeros((T, 2))
            c = np.zeros(T)
            al[0] = pi * B[0]
            c[0] = al[0].sum()
            al[0] /= c[0]
            for t in range(1, T):
                al[t] = (al[t - 1] @ A) * B[t]
                c[t] = al[t].sum()
                al[t] /= c[t]
            be = np.ones((T, 2))
            for t in range(T - 2, -1, -1):
                be[t] = A @ (B[t + 1] * be[t + 1]) / c[t + 1]
            g = al * be
            g /= g.sum(1, keepdims=True)
            xi = np.zeros((2, 2))
            for t in range(T - 1):
                m = al[t][:, None] * A * (B[t + 1] * be[t + 1])[None, :]
                xi += m / m.sum()
            A = xi / xi.sum(1, keepdims=True)
            e = np.clip((g.T @ Yc + 1 * self.p0) / (g.sum(0)[:, None] + 1), 0.005, 0.995)
            pi = g[0]
        self.p = (al[-1] @ A) @ e
        return self

    def predict(self, F, S):
        return np.tile(self.p, (len(F), 1))


class Hawkes_Point(Modelo):
    nombre = "Hawkes_Point"

    def fit(self, F, S, Y, beta=0.5):
        self.mu = (Y.sum(0) + 5 * self.p0) / (len(Y) + 5)
        self.w = np.exp(-beta * np.arange(1, L_SEQ + 1))
        seq = F[:, self.lay["seq"]].reshape(len(F), L_SEQ, self.K)
        exc = np.einsum("l,nlk->nk", self.w, seq - self.mu)
        best = (None, np.inf)
        for a in np.linspace(0, 0.3, 31):
            P = np.clip(self.mu + a * exc, 1e-4, 1 - 1e-4)
            ll = -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean()
            if ll < best[1]:
                best = (a, ll)
        self.a = best[0]
        return self

    def predict(self, F, S):
        seq = F[:, self.lay["seq"]].reshape(len(F), L_SEQ, self.K)
        return self.mu + self.a * np.einsum("l,nlk->nk", self.w, seq - self.mu)


class HierBayes_Session(Modelo):
    nombre = "HierBayes_Session"

    def fit(self, F, S, Y, kappa=200.0):
        self.glob = (Y.sum(0) + 5 * self.p0) / (len(Y) + 5)
        ns = len(self.sp.sesiones)
        self.ps = np.vstack([(Y[S == s].sum(0) + kappa * self.glob) / ((S == s).sum() + kappa) for s in range(ns)])
        return self

    def predict(self, F, S):
        return self.ps[np.clip(S, 0, len(self.ps) - 1)]


class Tensor_CP(Modelo):
    """CP rank-2 por ALS sobre el tensor (bloque de 25 sorteos x sesión x salida); persistencia del último bloque."""
    estocastico = True
    nombre = "Tensor_CP"

    def fit(self, F, S, Y, bloque=25, R=2, iters=15):
        ns = len(self.sp.sesiones)
        nb = len(Y) // bloque
        if nb < 4:
            self.ok = False
            self.p = Y.mean(0)
            return self
        T = np.zeros((nb, ns, self.K))
        for b in range(nb):
            sl = slice(len(Y) - (nb - b) * bloque, len(Y) - (nb - b - 1) * bloque)
            for s in range(ns):
                m = S[sl] == s
                T[b, s] = Y[sl][m].mean(0) if m.any() else Y.mean(0)
        rng = np.random.default_rng(self.seed)
        A, B, C = (rng.standard_normal((d, R)) * 0.1 + 0.5 for d in T.shape)

        def kr(X, Z):
            return np.einsum("ir,jr->ijr", X, Z).reshape(-1, X.shape[1])
        for _ in range(iters):
            A = T.reshape(nb, -1) @ kr(B, C) @ np.linalg.pinv((B.T @ B) * (C.T @ C))
            B = T.transpose(1, 0, 2).reshape(ns, -1) @ kr(A, C) @ np.linalg.pinv((A.T @ A) * (C.T @ C))
            C = T.transpose(2, 0, 1).reshape(self.K, -1) @ kr(A, B) @ np.linalg.pinv((A.T @ A) * (B.T @ B))
        self.rec = np.einsum("r,sr,kr->sk", A[-1], B, C)
        self.ok = True
        return self

    def predict(self, F, S):
        if not self.ok:
            return np.tile(self.p, (len(F), 1))
        return self.rec[np.clip(S, 0, len(self.rec) - 1)]


# ----------------------------------------------------------------------------------------------
# Modelos neuronales PyTorch (CUDA con fallback a CPU): lotes grandes, early stopping temporal estricto
# ----------------------------------------------------------------------------------------------
class _TorchBase(Modelo):
    """Entrena con las filas MÁS ANTIGUAS y valida con el último 20% (orden temporal, sin barajar): early stopping
    sin ver el futuro. La salida arranca en logit(p0) y se proyecta con `_norm_rows` como todo el zoo."""
    estocastico = True
    requiere = "torch"
    disponible = _pt is not None
    EPOCAS, PACIENCIA, LR, WD = 60, 6, 3e-3, 1e-2

    def _red(self, d):
        raise NotImplementedError

    def _entradas(self, F, S):
        raise NotImplementedError

    def _perdida(self):
        """Pérdida (salida_red, Y) -> escalar. Por defecto BCE con logits; LSTM-CRF la sustituye por -log p(y)."""
        return _pt.nn.BCEWithLogitsLoss()

    def _probs(self, salida):
        """Salida de la red -> probabilidades marginales por esfera."""
        return _pt.sigmoid(salida)

    def fit(self, F, S, Y):
        torch = _pt
        g = _gestor()
        dev = g.device()
        torch.manual_seed(self.seed)
        X = self._entradas(F, S).astype(np.float32)
        self.mu = X.mean(0, keepdims=True)
        self.sd = np.clip(X.std(0, keepdims=True), 1e-6, None)
        X = (X - self.mu) / self.sd
        Y = np.asarray(Y, np.float32)
        n = len(X)
        nv = max(20, int(0.2 * n)) if n >= 100 else 0
        ntr = n - nv
        self._forma = tuple(X.shape[1:])
        self.net = self._red(self._forma).to(dev)
        with torch.no_grad():                                   # sesgo inicial = logit(p0)
            self.net.salida.bias.fill_(float(np.log(self.p0 / (1 - self.p0))))
        Xt, Yt = torch.as_tensor(X[:ntr], device=dev), torch.as_tensor(Y[:ntr], device=dev)
        Xv = torch.as_tensor(X[ntr:], device=dev) if nv else None
        Yv = torch.as_tensor(Y[ntr:], device=dev) if nv else None
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.LR, weight_decay=self.WD)
        lf = self._perdida()
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=g.amp)
        except Exception:                                                  # pragma: no cover
            scaler = torch.cuda.amp.GradScaler(enabled=g.amp)
        lote = int(min(ntr, max(256, g.lote_para_vram(4 * int(np.prod(X.shape[1:])) * 8, max_lote=8192))))
        mejor, estado, sin = float("inf"), None, 0
        for ep in range(self.EPOCAS):
            self.net.train()
            perm = torch.randperm(ntr, device=dev)
            for s0 in range(0, ntr, lote):
                ib = perm[s0:s0 + lote]
                opt.zero_grad(set_to_none=True)
                with g.autocast():
                    lo = self.net(Xt[ib])
                loss = lf(lo.float(), Yt[ib])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            if nv:
                self.net.eval()
                with torch.no_grad(), g.autocast():
                    v = float(lf(self.net(Xv).float(), Yv))
                if v < mejor - 1e-7:
                    mejor, sin = v, 0
                    estado = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
                else:
                    sin += 1
                    if sin >= self.PACIENCIA:
                        break
        if estado is not None:
            self.net.load_state_dict(estado)
        self.net.eval()
        return self

    def __getstate__(self):
        """Las redes se definen como clases locales (no serializables por pickle): se guarda solo el state_dict en CPU
        y la forma de entrada, y al cargar se reconstruye la arquitectura con `_red`."""
        st = dict(self.__dict__)
        net = st.pop("net", None)
        if net is not None:
            st["_estado_red"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        return st

    def __setstate__(self, st):
        est = st.pop("_estado_red", None)
        self.__dict__.update(st)
        if est is not None:
            net = self._red(self._forma)
            net.load_state_dict(est)
            net.eval()
            self.net = net

    def a_cpu(self):
        """Mueve la red a CPU (antes de serializar con joblib, para poder cargarla en una máquina sin CUDA)."""
        if getattr(self, "net", None) is not None:
            self.net.to("cpu")
        return self

    def predict(self, F, S):
        torch = _pt
        g = _gestor()
        X = (self._entradas(F, S).astype(np.float32) - self.mu) / self.sd
        dev = next(self.net.parameters()).device               # la red puede estar en CPU tras `a_cpu`
        with torch.no_grad():
            if dev.type == "cuda":
                with g.autocast():
                    p = self._probs(self.net(torch.as_tensor(X, device=dev)).float())
            else:
                p = self._probs(self.net(torch.as_tensor(X, device=dev)).float())
        return p.cpu().numpy().astype(float)


class Torch_MLP(_TorchBase):
    nombre = "Torch_MLP"

    def _entradas(self, F, S):
        return _X_ext(self, F, S)

    def _red(self, shape):
        nn = _pt.nn

        class Red(nn.Module):
            def __init__(s, d, K):
                super().__init__()
                s.cuerpo = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.GELU())
                s.salida = nn.Linear(64, K)

            def forward(s, x):
                return s.salida(s.cuerpo(x))
        return Red(int(shape[0]), self.K)


class Torch_GRU(_TorchBase):
    nombre = "Torch_GRU"

    def _entradas(self, F, S):
        return F[:, self.lay["seq"]].reshape(len(F), L_SEQ, self.K)

    def _red(self, shape):
        nn = _pt.nn

        class Red(nn.Module):
            def __init__(s, K):
                super().__init__()
                s.gru = nn.GRU(K, 32, batch_first=True)
                s.drop = nn.Dropout(0.3)
                s.salida = nn.Linear(32, K)

            def forward(s, x):
                h, _ = s.gru(x)
                return s.salida(s.drop(h[:, -1]))
        return Red(self.K)

    def fit(self, F, S, Y):
        return super().fit(F, S, Y)


class Torch_LSTM(_TorchBase):
    """LSTM de secuencia de sorteos con cabeza lineal (línea base SIN acoplamiento: ablación del CRF)."""
    nombre = "Torch_LSTM"
    CRF = False

    def _entradas(self, F, S):
        return F[:, self.lay["seq"]].reshape(len(F), L_SEQ, self.K)

    def _red(self, shape):
        nn = _pt.nn
        sp = self.sp
        usar_crf = self.CRF

        class Red(nn.Module):
            def __init__(s, K):
                super().__init__()
                s.lstm = nn.LSTM(K, 48, batch_first=True)
                s.drop = nn.Dropout(0.3)
                s.salida = nn.Linear(48, K)
                if usar_crf:                                # transiciones 2x2 entre esferas vecinas, inicio en 0
                    s.trans = nn.Parameter(_pt.zeros(2, 2))

            def forward(s, x):
                h, _ = s.lstm(x)
                return s.salida(s.drop(h[:, -1]))
        return Red(self.K)


class Torch_LSTMCRF(Torch_LSTM):
    """
    LSTM + CRF de cadena lineal (ver crf_lineal.py) sobre las esferas en orden numérico: la pérdida es el -log p(y)
    exacto (algoritmo hacia adelante) y las probabilidades son marginales por forward-backward. Con transiciones = 0
    equivale a Torch_LSTM; el CRF solo cambia algo si aprende acoplamiento entre esferas vecinas. Sin ella no hay forma
    de que 'sepa' que el sorteo es una combinación: en loterías justas se espera que no aporte (se mide, no se supone).
    """
    nombre = "Torch_LSTMCRF"
    CRF = True

    def _grupos(self):
        sp = self.sp
        return (1, sp.V) if sp.tipo == "subset" else (sp.n, sp.V)

    def _perdida(self):
        import crf_lineal as crf
        torch = _pt
        G, V = self._grupos()

        def f(lo, y):
            B = lo.shape[0]
            e = lo.float().reshape(B * G, V)
            yy = y.float().reshape(B * G, V)
            return crf.nll(torch, e, self.net.trans, yy)
        return f

    def _probs(self, salida):
        import crf_lineal as crf
        torch = _pt
        G, V = self._grupos()
        B = salida.shape[0]
        p = crf.marginales(torch, salida.float().reshape(B * G, V), self.net.trans.to(salida.device))
        return p.reshape(B, G * V)


class ElasticNet(Modelo):
    """Regresión de red elástica (ISLR/Kuhn, equivalente a glmnet con alpha=0.5): mezcla de L1 y L2, sin fuga."""
    nombre = "ElasticNet"

    def fit(self, F, S, Y):
        from sklearn.linear_model import ElasticNet as EN
        X = _X_red(self, F, S)
        self.mu, self.sd = X.mean(0), np.clip(X.std(0), 1e-9, None)
        self.m = EN(alpha=0.01, l1_ratio=0.5, max_iter=2000).fit((X - self.mu) / self.sd, Y)
        return self

    def predict(self, F, S):
        return self.m.predict((_X_red(self, F, S) - self.mu) / self.sd)


ZOO = [Uniforme, Frecuencia, Frec_EWM, Markov, NaiveBayes_Forensic, Shrink_Frec, Hazard_Atraso, Analogos_kNN,
       LogReg, LogReg_L1, Ridge, Lasso, Poly_Drift, DecisionTree_Rules, RandomForest_Calibrated,
       ExtraTrees_Calibrated, GradBoost, XGBoost, KMeans_regimen, GMM_Regime, Agglomerative_Regime, AR_lags,
       VAR_Chambers, HoltWinters_Drift, SARIMAX_Session, MLP, LSTM, GRU, Transformer, CNN1D, Kalman_Drift,
       HMM_Regime, Hawkes_Point, HierBayes_Session, Tensor_CP, Torch_MLP, Torch_GRU, Torch_LSTM, Torch_LSTMCRF, ElasticNet]
RAPIDOS = ["Uniforme", "Frecuencia", "Frec_EWM", "Markov", "NaiveBayes_Forensic", "Shrink_Frec", "Hazard_Atraso",
           "Ridge", "Poly_Drift", "DecisionTree_Rules", "KMeans_regimen", "AR_lags", "VAR_Chambers",
           "HoltWinters_Drift", "Kalman_Drift", "Hawkes_Point", "HierBayes_Session", "Tensor_CP"]


PESADOS = ["Analogos_kNN", "LogReg", "LogReg_L1", "Lasso", "RandomForest_Calibrated", "ExtraTrees_Calibrated",
           "GradBoost", "XGBoost", "GMM_Regime", "Agglomerative_Regime", "SARIMAX_Session", "MLP", "LSTM", "GRU",
           "Transformer", "CNN1D", "HMM_Regime", "Torch_MLP", "Torch_GRU", "Torch_LSTM", "Torch_LSTMCRF", "ElasticNet"]
TODOS = [c.nombre for c in ZOO]
ESTOCASTICOS = [c.nombre for c in ZOO if c.estocastico]


def base_nombre(etiqueta):
    """'RandomForest_Calibrated#s3' -> 'RandomForest_Calibrated'."""
    return str(etiqueta).split("#")[0]


def etiqueta(nombre, s=0):
    return f"{nombre}#s{int(s)}"


def categoria(nombre):
    """'Rápido' / 'Pesado' para la UI."""
    return "Rápido" if nombre in RAPIDOS else "Pesado"


def construir_zoo(sp, nombres=None):
    """(modelos disponibles dict nombre->clase, no disponibles dict nombre->motivo)."""
    ok, no = {}, {}
    for c in ZOO:
        if nombres is not None and c.nombre not in nombres:
            continue
        if c.disponible:
            ok[c.nombre] = c
        else:
            no[c.nombre] = f"requiere {c.requiere} (no instalado): pip install {c.requiere}"
    return ok, no


# ----------------------------------------------------------------------------------------------
# Walk-forward, evaluación, ensamble y Honesty Gate
# ----------------------------------------------------------------------------------------------
def walk_forward(cls, ds, sp, start, refit_cada=100, ventana=1500, db=audit_db.DB_DEFECTO, seed=0, progreso=None):
    """
    Predicciones fuera de muestra para los sorteos start..N-1 (y la fila N: próximo sorteo).
    Devuelve P:(N-start+1, K); la última fila es la predicción del siguiente sorteo.
    Entrenamiento en cada refit: filas [max(0,i-ventana), i) — solo pasado.
    """
    sp = gs.spec(sp)
    F, S, Y = ds["F"], ds["S"], ds["Y"]
    N = len(Y)
    P = np.zeros((N - start + 1, sp.K))
    m = None
    for j, i in enumerate(range(start, N + 1)):
        if m is None or (j % refit_cada == 0):
            lo = max(0, i - ventana)
            try:
                m = cls(sp, seed=seed).fit(F[lo:i], S[lo:i], Y[lo:i])
            except Exception as e:
                audit_db.log_error(f"fit:{cls.nombre}", e, db, mostrar=(j == 0))
                m = Uniforme(sp, seed=seed)
        P[j] = m.predict(F[i:i + 1], S[i:i + 1])[0]
        if progreso is not None and (j % 25 == 0 or i == N):
            progreso((j + 1) / (N - start + 1))
    return _norm_rows(P, sp)


def evaluar(P, Y, sp):
    """Métricas por modelo sobre predicciones P (len(Y),K) y resultados Y."""
    sp = gs.spec(sp)
    ll = gs.logloss_binario(P, Y)
    llu = gs.logloss_uniforme(sp)
    d = llu - ll                       # >0: mejor que uniforme
    br = gs.brier_binario(P, Y)
    bru = gs.brier_binario(np.full_like(P, sp.p0), Y)
    h = len(d) // 2
    sd = d.std(ddof=1) if len(d) > 2 else 0.0
    se = sd / math.sqrt(len(d)) if len(d) > 2 else float("nan")
    degenerado = not np.isfinite(se) or sd < 1e-10   # p.ej. el propio modelo Uniforme: sin información
    z = 0.0 if degenerado else d.mean() / se
    return {"logloss": float(ll.mean()), "logloss_unif": llu, "delta_ll": float(d.mean()),
            "delta_ll_h1": float(d[:h].mean()), "delta_ll_h2": float(d[h:].mean()),
            "brier": float(br.mean()), "delta_brier": float((bru - br).mean()),
            "z": float(z), "p_unilateral": 0.5 if degenerado else float(stats.norm.sf(z)),
            "n": int(len(d))}


def honesty_gate(df_eval, alpha=0.05, n_ensayos=None):
    """
    ABIERTA solo si algún modelo tiene: p_Bonferroni < alpha, delta_ll > 0 y positivo en AMBAS mitades.
    n_ensayos = modelos x semillas probados (guarda contra supervivencia de la mejor semilla).
    """
    d = df_eval.drop(index=[i for i in df_eval.index if base_nombre(i) == "Uniforme"], errors="ignore").copy()
    M = n_ensayos or max(1, len(d))
    d["p_bonf"] = np.clip(d["p_unilateral"] * M, 0, 1)
    d["señal"] = (d["p_bonf"] < alpha) & (d["delta_ll"] > 0) & (d["delta_ll_h1"] > 0) & (d["delta_ll_h2"] > 0)
    abierta = bool(d["señal"].any())
    return ("ABIERTA" if abierta else "CERRADA"), d


def aprender_pesos(Plist, Y, sp, lam=5.0):
    """Pesos softmax del ensamble por L-BFGS-B minimizando log-loss + lam*||w-uniforme||^2 (penalización a
    la uniforme: el ensamble solo se aparta de ella si hay mejora real). Devuelve pesos (M,)."""
    sp = gs.spec(sp)
    M = len(Plist)
    Pst = np.stack(Plist)

    def f(th):
        w = np.exp(th - th.max())
        w /= w.sum()
        P = _norm_rows(np.tensordot(w, Pst, axes=1), sp)
        return gs.logloss_binario(P, Y).mean() + lam * ((w - 1 / M) ** 2).sum()
    r = optimize.minimize(f, np.zeros(M), method="L-BFGS-B")
    w = np.exp(r.x - r.x.max())
    return w / w.sum()


def pronostico_final(P_next, gate, sp):
    """Si la Honesty Gate está CERRADA, el pronóstico es 100% uniforme (sin ninguna señal)."""
    sp = gs.spec(sp)
    if gate != "ABIERTA":
        return gs.uniforme_vector(sp)
    return gs.normalizar_scores(sp, P_next)


if __name__ == "__main__":
    sp = gs.spec("Chispazo")
    d = gs.simular_sorteos(sp, 700, seed=1)
    Y = gs.indicadores(d, sp)
    ds = construir_dataset(Y, gs.sesion_codes(d, sp), sp)
    ok, no = construir_zoo(sp, RAPIDOS)
    filas = {}
    for n, c in ok.items():
        P = walk_forward(c, ds, sp, 400, refit_cada=150)
        filas[n] = evaluar(P[:-1], Y[400:], sp)
    print(pd.DataFrame(filas).T[["delta_ll", "p_unilateral"]].round(5))
