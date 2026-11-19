#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
outliers_forensic.py - Pilar 5: detección de sorteos atípicos, calibrada con sorteos justos simulados.

Idea: cada sorteo se resume en un vector de rasgos (suma, rango, rachas, paridad, repeticiones...). Cada
detector se ENTRENA solo con M=100 000 (configurable) sorteos justos de Monte Carlo y se evalúa sobre los
sorteos reales. El p-valor de un sorteo es la fracción de sorteos justos igual o más extremos; después se
contrasta si el número de sorteos reales con p<0.01 excede lo esperado (binomial) y si la distribución
de p-valores es uniforme (KS). Así no se depende de umbrales de 'contamination' arbitrarios.

Detectores: ECOD, COPOD, IForest, LOF, OneClassSVM, AutoEncoder (PyOD si está instalado; si no, versiones
propias/scikit-learn con aviso explícito) y agrupamiento HDBSCAN/DBSCAN (fracción de ruido vs nula MC).
"""
import os
import math
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

import numpy as np
import pandas as pd
from scipy import stats

import audit_db
import forensics as fz
import games_spec as gs

try:
    import pyod  # noqa: F401
    from pyod.models.ecod import ECOD as _PyECOD
    from pyod.models.copod import COPOD as _PyCOPOD
    PYOD = True
except Exception:
    PYOD = False
try:
    import hdbscan as _hdbscan_lib
except Exception:
    _hdbscan_lib = None


# ----------------------------------------------------------------------------------------------
# Rasgos por sorteo
# ----------------------------------------------------------------------------------------------
NOMBRES_RASGOS_SUBSET = ["suma_z", "rango", "minimo", "maximo", "pares_consecutivos", "n_pares", "n_bajos",
                         "desv_est", "brecha_max", "n_decada_max"]
NOMBRES_RASGOS_POS = ["suma_z", "distintos", "n_pares", "n_bajos", "desv_est", "repetidos_adyacentes",
                      "racha_ascendente", "racha_descendente", "es_palindromo", "moda_freq"]


def rasgos(vals, sp):
    sp = gs.spec(sp)
    A = np.asarray(vals, dtype=float)
    N, n = A.shape
    mid = sp.vmin + (sp.V - 1) / 2.0
    suma_z = (A.mean(1) - mid) / (math.sqrt((sp.V ** 2 - 1) / 12) / math.sqrt(n))
    desv = A.std(1)
    bajos = (A < mid).sum(1)
    pares = (A % 2 == 0).sum(1)
    if sp.tipo == "subset":
        d = np.diff(A, axis=1)
        dec = ((A - sp.vmin) // 10).astype(int)
        nd = np.array([np.bincount(r).max() for r in dec])
        return np.column_stack([suma_z, A[:, -1] - A[:, 0], A[:, 0], A[:, -1], (d == 1).sum(1), pares, bajos,
                                desv, d.max(1), nd])
    d = np.diff(A, axis=1)
    distintos = np.array([len(set(r)) for r in A.astype(int)])
    asc = np.array([_racha(r > 0) for r in d])
    desc = np.array([_racha(r < 0) for r in d])
    moda = np.array([np.bincount(r.astype(int)).max() for r in A - sp.vmin])
    pal = (A == A[:, ::-1]).all(1).astype(float)
    return np.column_stack([suma_z, distintos, pares, bajos, desv, (d == 0).sum(1), asc, desc, pal, moda])


def _racha(b):
    m = c = 0
    for v in b:
        c = c + 1 if v else 0
        m = max(m, c)
    return m


# ----------------------------------------------------------------------------------------------
# Detectores (interfaz: fit(X_justo) / score(X) -> mayor = más atípico)
# ----------------------------------------------------------------------------------------------
class _ECDF:
    def __init__(self, X):
        self.S = np.sort(X, axis=0)
        self.n = len(X)
        self.skew = stats.skew(X, axis=0)

    def colas(self, X):
        L = np.empty_like(X, dtype=float)
        R = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            L[:, j] = (np.searchsorted(self.S[:, j], X[:, j], side="right") + 1) / (self.n + 2)
            R[:, j] = (self.n - np.searchsorted(self.S[:, j], X[:, j], side="left") + 1) / (self.n + 2)
        return -np.log(L), -np.log(R)


class ECOD:
    nombre = "ECOD"

    def fit(self, X):
        self.e = _ECDF(X)
        if PYOD:
            self.m = _PyECOD().fit(X)
        return self

    def score(self, X):
        if PYOD:
            return self.m.decision_function(X)
        ol, orr = self.e.colas(X)
        oa = np.where(self.e.skew < 0, ol, orr)
        return np.maximum.reduce([ol.sum(1), orr.sum(1), oa.sum(1)])


class COPOD:
    nombre = "COPOD"

    def fit(self, X):
        self.e = _ECDF(X)
        if PYOD:
            self.m = _PyCOPOD().fit(X)
        return self

    def score(self, X):
        if PYOD:
            return self.m.decision_function(X)
        ol, orr = self.e.colas(X)  # variante: cola más extrema por dimensión
        return np.maximum(ol, orr).sum(1)


class IForest:
    nombre = "IForest"

    def fit(self, X):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, random_state=0, n_jobs=(1 if os.environ.get('LOTTERY_EN_PARALELO') else -1)).fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class LOF:
    nombre = "LOF"

    def fit(self, X, cap=4000, seed=0):
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.preprocessing import StandardScaler
        idx = np.random.default_rng(seed).choice(len(X), min(cap, len(X)), replace=False)
        self.sc = StandardScaler().fit(X[idx])
        self.m = LocalOutlierFactor(n_neighbors=30, novelty=True).fit(self.sc.transform(X[idx]))
        return self

    def score(self, X):
        return -self.m.score_samples(self.sc.transform(X))


class OCSVM:
    nombre = "OneClassSVM"

    def fit(self, X, cap=3000, seed=0):
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import OneClassSVM
        idx = np.random.default_rng(seed).choice(len(X), min(cap, len(X)), replace=False)
        self.sc = StandardScaler().fit(X[idx])
        self.m = OneClassSVM(nu=0.05, gamma="scale").fit(self.sc.transform(X[idx]))
        return self

    def score(self, X):
        return -self.m.score_samples(self.sc.transform(X))


class AutoEncoder:
    nombre = "AutoEncoder"

    def fit(self, X, cap=8000, seed=0):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        idx = np.random.default_rng(seed).choice(len(X), min(cap, len(X)), replace=False)
        self.sc = StandardScaler().fit(X[idx])
        Z = self.sc.transform(X[idx])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = MLPRegressor(hidden_layer_sizes=(16, 4, 16), max_iter=60, random_state=seed).fit(Z, Z)
        return self

    def score(self, X):
        Z = self.sc.transform(X)
        return ((self.m.predict(Z) - Z) ** 2).mean(1)


DETECTORES_OUT = [ECOD, COPOD, IForest, LOF, OCSVM, AutoEncoder]


def estado_librerias():
    return {"pyod": PYOD, "hdbscan(lib)": _hdbscan_lib is not None,
            "nota": "" if PYOD else "pyod no instalado: ECOD/COPOD/AutoEncoder usan implementación propia/scikit-learn"}


# ----------------------------------------------------------------------------------------------
# Calibración y prueba global
# ----------------------------------------------------------------------------------------------
def pvalores_empiricos(score_justo, score_real):
    s = np.sort(score_justo)
    return (1 + (len(s) - np.searchsorted(s, score_real, side="left"))) / (len(s) + 1)


def correr_outliers(draws, sp, n_calibracion=100_000, seed=0, alpha=0.01, db=audit_db.DB_DEFECTO):
    """
    Devuelve (resumen DataFrame, detalle DataFrame con p por sorteo y detector).
    resumen: detector, n_real, n_extremos(p<alpha), esperados, p_binomial, p_KS_uniforme, disponible/nota.
    """
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    rng = np.random.default_rng(seed)
    Xf = rasgos(fz.simular_vals(sp, n_calibracion, rng), sp)
    Xr = rasgos(vals, sp)
    filas, det = [], pd.DataFrame({"concurso": draws["concurso"].to_numpy()})
    for cls in DETECTORES_OUT:
        nombre = cls.nombre
        try:
            m = cls().fit(Xf)
            sf, sr = m.score(Xf if len(Xf) <= 20000 else Xf[:20000]), m.score(Xr)
            p = pvalores_empiricos(sf, sr)
            k = int((p < alpha).sum())
            pb = float(stats.binomtest(k, N, alpha, alternative="greater").pvalue)
            pk = float(stats.kstest(p, "uniform").pvalue)
            det[f"p_{nombre}"] = p
            filas.append({"detector": nombre, "n_real": N, "n_extremos": k, "esperados": N * alpha,
                          "p_binomial": pb, "p_KS_uniforme": pk, "nota": ""})
        except Exception as e:
            audit_db.log_error(f"outliers:{nombre}", e, db)
            filas.append({"detector": nombre, "n_real": N, "n_extremos": None, "esperados": N * alpha,
                          "p_binomial": float("nan"), "p_KS_uniforme": float("nan"),
                          "nota": f"ERROR {type(e).__name__}: {e}"})
    for nombre, fn in (("HDBSCAN", _frac_ruido_hdbscan), ("DBSCAN", _frac_ruido_dbscan)):
        try:
            Xs = (Xr - Xf.mean(0)) / np.clip(Xf.std(0), 1e-9, None)
            obs = fn(Xs[-min(N, 1500):])
            nulas = []
            for b in range(20):
                Xb = rasgos(fz.simular_vals(sp, min(N, 1500), rng), sp)
                nulas.append(fn((Xb - Xf.mean(0)) / np.clip(Xf.std(0), 1e-9, None)))
            nulas = np.array(nulas)
            p = float((1 + (np.abs(nulas - nulas.mean()) >= abs(obs - nulas.mean())).sum()) / (len(nulas) + 1))
            filas.append({"detector": nombre, "n_real": min(N, 1500), "n_extremos": None, "esperados": None,
                          "p_binomial": p, "p_KS_uniforme": float("nan"),
                          "nota": f"fracción de ruido obs={obs:.4f} vs nula MC={nulas.mean():.4f}"
                                  + (" (lib hdbscan)" if _hdbscan_lib and nombre == "HDBSCAN" else
                                     " (sklearn)" if nombre == "HDBSCAN" else "")})
        except Exception as e:
            audit_db.log_error(f"outliers:{nombre}", e, db)
            filas.append({"detector": nombre, "n_real": N, "n_extremos": None, "esperados": None,
                          "p_binomial": float("nan"), "p_KS_uniforme": float("nan"),
                          "nota": f"ERROR {type(e).__name__}: {e}"})
    res = pd.DataFrame(filas)
    res["q_BH"] = fz.bh_qvalues(res["p_binomial"].astype(float).to_numpy())
    return res, det


def _frac_ruido_hdbscan(X):
    if _hdbscan_lib is not None:
        lab = _hdbscan_lib.HDBSCAN(min_cluster_size=25).fit_predict(X)
    else:
        from sklearn.cluster import HDBSCAN
        lab = HDBSCAN(min_cluster_size=25).fit_predict(X)
    return float((lab == -1).mean())


def _frac_ruido_dbscan(X):
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors
    k = 2 * X.shape[1]
    d = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1]
    eps = float(np.percentile(d, 90))  # eps fijo por percentil de la muestra: la nula usa el mismo esquema
    return float((DBSCAN(eps=eps, min_samples=k).fit_predict(X) == -1).mean())


def top_atipicos(draws, detalle, detector="IForest", n=10):
    col = f"p_{detector}"
    if col not in detalle:
        return pd.DataFrame()
    d = draws.copy()
    d["p"] = detalle[col].to_numpy()
    return d.sort_values("p").head(n)


if __name__ == "__main__":
    sp = gs.spec(sys.argv[1] if len(sys.argv) > 1 else "Chispazo")
    d = gs.simular_sorteos(sp, 1000, seed=2)
    r, _ = correr_outliers(d, sp, n_calibracion=20000)
    print(r.to_string())
