#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
econometrics_forensic.py - Pilar 6: anti-selección financiera y econometría de conteos/cuantiles.

Hipótesis: un operador que quisiera reducir pagos favorecería combinaciones IMPOPULARES (pocos coganadores).
Se prueba con modelos que no requieren statsmodels (implementados con numpy/scipy):

  * Logit condicional (muestreo de Bernoulli condicional de n entre V) de la inclusión de cada número contra
    covariables de popularidad (<=31 'fechas', <=12 'meses', 7, múltiplos de 10). H0: beta = 0 (LRT).
  * GLM Binomial Negativa (NB2, IRLS + alfa por ML) del número de 'números populares' por sorteo contra
    tendencia, sesión y log-bolsa.
  * Regresión cuantílica (tau=0.05, 0.5, 0.95; programación lineal HiGHS) de la media estandarizada contra
    tendencia: colas que se mueven distinto indican cambio de forma, no solo de nivel.
  * Asimetría de 'responsabilidad' (liability): sesgo de la popularidad esperada de la combinación vs nula MC.
  * Benford (primer dígito de la bolsa, si hay columna BOLSA) y dígito terminal de los números.
  * Diagnóstico: VIF, Durbin-Watson, Ljung-Box, Jarque-Bera, Breusch-Pagan sobre los residuos de MCO.
"""
import math
import sys

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats
from scipy.special import gammaln

import audit_db
import forensics as fz
import games_spec as gs


# ----------------------------------------------------------------------------------------------
# Covariables
# ----------------------------------------------------------------------------------------------
def covariables_popularidad(sp):
    """Matriz (V, p) de covariables por valor y sus nombres."""
    sp = gs.spec(sp)
    v = np.arange(sp.vmin, sp.vmin + sp.V)
    if sp.tipo == "subset" and sp.V >= 31:
        X = np.column_stack([(v <= 31), (v <= 12), (v == 7), (v % 10 == 0)]).astype(float)
        return X, ["es_fecha_<=31", "es_mes_<=12", "es_siete", "es_multiplo_10"]
    if sp.tipo == "subset":
        X = np.column_stack([(v <= 12), (v == 7), (v % 10 == 0)]).astype(float)
        return X, ["es_<=12", "es_siete", "es_multiplo_10"]
    mid = sp.vmin + (sp.V - 1) / 2
    X = np.column_stack([(v == sp.vmin), (v == 7), (v > mid)]).astype(float)
    return X, ["es_primero", "es_siete", "es_alto"]


def cargar_bolsas(sp, data_dir="Data"):
    """Serie BOLSA alineada con draws (si el CSV tiene la columna). Devuelve Series o None."""
    import os
    sp = gs.spec(sp)
    ruta = os.path.join(data_dir, sp.archivo)
    if not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    cb = gs._col(df, ["BOLSA", "PREMIO", "MONTO"])
    cc = gs._col(df, ["CONCURSO", "SORTEO"])
    if cb is None or cc is None:
        return None
    s = pd.to_numeric(df[cb], errors="coerce")
    return pd.Series(s.values, index=pd.to_numeric(df[cc], errors="coerce").values).dropna()


def construir_X(draws, sp, bolsas=None):
    """Diseño [1, tendencia, dummies de sesión (k-1), log_bolsa?]. Devuelve (X, nombres)."""
    sp = gs.spec(sp)
    N = len(draws)
    cols, nom = [np.ones(N), np.linspace(-1, 1, N)], ["const", "tendencia"]
    ses = gs.sesion_codes(draws, sp)
    for k in range(1, len(sp.sesiones)):
        cols.append((ses == k).astype(float))
        nom.append(f"ses_{sp.sesiones[k]}")
    if bolsas is not None:
        b = bolsas.reindex(draws["concurso"].to_numpy()).to_numpy(dtype=float)
        if np.isfinite(b).mean() > 0.9 and np.nanmax(b) > 0:
            b = np.where(np.isfinite(b), b, np.nanmedian(b))
            lb = np.log(np.clip(b, 1, None))
            if lb.std() > 0:
                cols.append((lb - lb.mean()) / lb.std())
                nom.append("log_bolsa_z")
    return np.column_stack(cols), nom


# ----------------------------------------------------------------------------------------------
# Logit condicional
# ----------------------------------------------------------------------------------------------
def logit_condicional(vals, sp, Xv=None, nombres=None):
    """
    Ajusta P(S) ∝ exp(beta · Σ_{v∈S} x_v) (subset) o multinomial por posición (posicional).
    Devuelve DataFrame beta, se, z, p_wald y fila 'LRT' global (chi2, df, p).
    """
    sp = gs.spec(sp)
    if Xv is None:
        Xv, nombres = covariables_popularidad(sp)
    Xv = np.asarray(Xv, float)
    idx = vals - sp.vmin
    N, p = len(vals), Xv.shape[1]
    suma_x = Xv[idx.reshape(-1)].reshape(N, -1, p).sum(1).sum(0) if True else None

    def nll(b):
        eta = Xv @ b
        if sp.tipo == "subset":
            w = np.exp(eta - eta.max())
            e = fz._esim(w, sp.n)[sp.n]
            logZ = math.log(e) + sp.n * eta.max()
            return -(float(b @ suma_x) - N * logZ)
        lz = np.log(np.exp(eta).sum())
        return -(float(b @ suma_x) - N * sp.n * lz)
    r = optimize.minimize(nll, np.zeros(p), method="BFGS")
    b = r.x
    h = 1e-4
    H = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            ei, ej = np.eye(p)[i] * h, np.eye(p)[j] * h
            H[i, j] = (nll(b + ei + ej) - nll(b + ei - ej) - nll(b - ei + ej) + nll(b - ei - ej)) / (4 * h * h)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    z = b / se
    tab = pd.DataFrame({"covariable": nombres, "beta": b, "se": se, "z": z, "p_wald": 2 * stats.norm.sf(np.abs(z))})
    lrt = 2 * (nll(np.zeros(p)) - r.fun)
    glob = {"chi2": float(max(lrt, 0)), "df": p, "p": float(stats.chi2.sf(max(lrt, 0), p))}
    return tab, glob


# ----------------------------------------------------------------------------------------------
# GLM Binomial Negativa
# ----------------------------------------------------------------------------------------------
def _nb_ll(y, mu, a):
    r = 1.0 / a
    return float((gammaln(y + r) - gammaln(r) - gammaln(y + 1) + y * np.log(a * mu / (1 + a * mu))
                  - r * np.log(1 + a * mu)).sum())


def negbin_glm(y, X, nombres, offset=None, iters=60):
    """NB2 por IRLS con alfa por ML 1-D. Devuelve (tabla coef, alfa, loglik)."""
    y = np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else offset
    b = np.zeros(X.shape[1])
    b[0] = math.log(max(y.mean(), 1e-6)) - (off.mean() if offset is not None else 0)
    a = 0.1
    for _ in range(iters):
        eta = np.clip(X @ b + off, -30, 30)
        mu = np.exp(eta)
        W = mu / (1 + a * mu)
        zz = (eta - off) + (y - mu) / mu
        XtW = X.T * W
        bn = np.linalg.solve(XtW @ X + 1e-10 * np.eye(X.shape[1]), XtW @ zz)
        mu_n = np.exp(np.clip(X @ bn + off, -30, 30))
        an = optimize.minimize_scalar(lambda la: -_nb_ll(y, mu_n, math.exp(la)), bounds=(-12, 3),
                                      method="bounded").x
        an = math.exp(an)
        if np.max(np.abs(bn - b)) < 1e-8 and abs(an - a) < 1e-8:
            b, a = bn, an
            break
        b, a = bn, an
    mu = np.exp(np.clip(X @ b + off, -30, 30))
    W = mu / (1 + a * mu)
    cov = np.linalg.pinv((X.T * W) @ X)
    se = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    z = b / se
    tab = pd.DataFrame({"covariable": nombres, "coef": b, "se": se, "z": z, "p_wald": 2 * stats.norm.sf(np.abs(z))})
    return tab, float(a), _nb_ll(y, mu, a)


# ----------------------------------------------------------------------------------------------
# Regresión cuantílica (LP)
# ----------------------------------------------------------------------------------------------
def quantreg(y, X, tau):
    n, p = X.shape
    c = np.r_[np.zeros(p), np.full(n, tau), np.full(n, 1 - tau)]
    A = sparse.hstack([sparse.csr_matrix(X), sparse.eye(n), -sparse.eye(n)], format="csr")
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    r = optimize.linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    if not r.success:
        raise RuntimeError(f"quantreg tau={tau}: {r.message}")
    return r.x[:p]


# ----------------------------------------------------------------------------------------------
# Diagnósticos
# ----------------------------------------------------------------------------------------------
def vif(X, nombres):
    out = []
    for j in range(X.shape[1]):
        if nombres[j] == "const" or X[:, j].std() == 0:
            continue
        o = [k for k in range(X.shape[1]) if k != j]
        b, *_ = np.linalg.lstsq(X[:, o], X[:, j], rcond=None)
        r = X[:, j] - X[:, o] @ b
        r2 = 1 - (r @ r) / max(((X[:, j] - X[:, j].mean()) ** 2).sum(), 1e-12)
        out.append({"covariable": nombres[j], "VIF": float(1 / max(1 - r2, 1e-12))})
    return pd.DataFrame(out)


def ljung_box(res, lags=10):
    n = len(res)
    r = res - res.mean()
    den = r @ r
    ac = np.array([(r[k:] @ r[:-k]) / den for k in range(1, lags + 1)])
    q = n * (n + 2) * (ac ** 2 / (n - np.arange(1, lags + 1))).sum()
    return float(q), float(stats.chi2.sf(q, lags))


def diagnosticos_residuos(y, X, nombres):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    dw = float(((np.diff(res)) ** 2).sum() / (res @ res))
    q, pq = ljung_box(res)
    jb, pjb = stats.jarque_bera(res)
    g = res ** 2 / (res ** 2).mean()
    bg, *_ = np.linalg.lstsq(X, g, rcond=None)
    ess = ((X @ bg - g.mean()) ** 2).sum() / 2
    k = X.shape[1] - 1
    pbp = float(stats.chi2.sf(ess, k)) if k > 0 else float("nan")
    return pd.DataFrame([
        {"prueba": "Durbin-Watson", "estadistico": dw, "p_value": float("nan"), "nota": "≈2 sin autocorrelación"},
        {"prueba": "Ljung-Box(10)", "estadistico": q, "p_value": pq, "nota": ""},
        {"prueba": "Jarque-Bera", "estadistico": float(jb), "p_value": float(pjb), "nota": "normalidad de residuos"},
        {"prueba": "Breusch-Pagan", "estadistico": float(ess), "p_value": pbp, "nota": "heterocedasticidad"},
    ])


# ----------------------------------------------------------------------------------------------
# Benford, dígito terminal, liability
# ----------------------------------------------------------------------------------------------
def benford_primer_digito(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    if len(x) < 50:
        return float("nan"), float("nan"), float("nan")
    d = np.array([int(str(int(v))[0]) for v in x])
    obs = np.bincount(d, minlength=10)[1:]
    esp = len(d) * np.log10(1 + 1 / np.arange(1, 10))
    chi = float(((obs - esp) ** 2 / esp).sum())
    mad = float(np.abs(obs / len(d) - esp / len(d)).mean())
    return chi, float(stats.chi2.sf(chi, 8)), mad


def digito_terminal(vals, sp):
    sp = gs.spec(sp)
    t = (vals.reshape(-1)) % 10
    obs = np.bincount(t, minlength=10)
    pv = np.array([(np.arange(sp.vmin, sp.vmin + sp.V) % 10 == d).sum() for d in range(10)], float)
    pv /= pv.sum()
    esp = pv * len(t)
    ok = esp > 0
    chi = float(((obs[ok] - esp[ok]) ** 2 / esp[ok]).sum())
    return chi, float(stats.chi2.sf(chi, ok.sum() - 1))


def liability(vals, sp):
    """Popularidad esperada de la combinación (peso 1.6 si <=31; en posicional, 1.3 si es 7 o 0)."""
    sp = gs.spec(sp)
    if sp.tipo == "subset" and sp.V >= 31:
        w = np.where(vals <= 31, 1.6, 1.0)
    elif sp.tipo == "subset":
        w = np.where(vals <= 12, 1.6, 1.0)
    else:
        w = np.where((vals == 7) | (vals == sp.vmin), 1.3, 1.0)
    return w.sum(1)


# ----------------------------------------------------------------------------------------------
# Orquestación
# ----------------------------------------------------------------------------------------------
def correr_econometria(draws, sp, bolsas=None, B=40, seed=0, db=audit_db.DB_DEFECTO, cap_cuantil=1200):
    """
    Devuelve dict de DataFrames: 'resumen' (todas las pruebas con p_value y q_BH), 'logit_condicional',
    'negbin', 'cuantilica', 'vif', 'residuos'. Los errores se registran y se anotan en 'resumen'.
    """
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    rng = np.random.default_rng(seed)
    X, nom = construir_X(draws, sp, bolsas)
    ser = fz._serie(vals, sp)
    out, res = {}, []

    def reg(nombre, est, p, nota=""):
        res.append({"prueba": nombre, "estadistico": est, "p_value": p, "nota": nota})

    def seguro(nombre, f):
        try:
            f()
        except Exception as e:
            audit_db.log_error(f"econometria:{nombre}", e, db)
            res.append({"prueba": nombre, "estadistico": float("nan"), "p_value": float("nan"),
                        "nota": f"ERROR {type(e).__name__}: {e}"})

    def _logit():
        tab, g = logit_condicional(vals, sp)
        out["logit_condicional"] = tab
        reg("logit_condicional_LRT(popularidad)", g["chi2"], g["p"], f"df={g['df']}")

    def _nb():
        Xv, _ = covariables_popularidad(sp)
        y = Xv[(vals - sp.vmin).reshape(-1), 0].reshape(N, -1).sum(1)  # primer covariable = 'popular'
        tab, a, ll = negbin_glm(y, X, nom)
        out["negbin"] = tab.assign(alfa=a, loglik=ll)
        for _, r in tab.iterrows():
            if r["covariable"] != "const":
                reg(f"negbin[{r['covariable']}]", r["z"], r["p_wald"], f"alfa={a:.4f}")

    def _qr():
        Xq, yq = X[-cap_cuantil:], ser[-cap_cuantil:]
        filas = []
        for tau in (0.05, 0.5, 0.95):
            b = quantreg(yq, Xq, tau)
            nulas = []
            for _ in range(B):
                yb = fz._serie(fz.simular_vals(sp, len(yq), rng), sp)
                nulas.append(quantreg(yb, Xq, tau)[1])
            nulas = np.array(nulas)
            m = nulas.mean()
            p = float((1 + (np.abs(nulas - m) >= abs(b[1] - m)).sum()) / (B + 1))
            filas.append({"tau": tau, "pendiente_tendencia": b[1], "p_MC": p, "intercepto": b[0]})
            reg(f"quantreg_tendencia_tau{tau}", float(b[1]), p, f"MC B={B}")
        out["cuantilica"] = pd.DataFrame(filas)

    def _liab():
        L = liability(vals, sp)
        sk = float(stats.skew(L))
        nulas = np.array([stats.skew(liability(fz.simular_vals(sp, N, rng), sp)) for _ in range(B * 2)])
        m = nulas.mean()
        reg("liability_asimetria", sk, float((1 + (np.abs(nulas - m) >= abs(sk - m)).sum()) / (len(nulas) + 1)),
            f"media L={L.mean():.3f}")

    def _terminal():
        chi, p = digito_terminal(vals, sp)
        reg("digito_terminal", chi, p, "chi2 vs esperado por composición del universo")

    def _benford():
        if bolsas is None:
            return
        b = bolsas.reindex(draws["concurso"].to_numpy()).dropna().to_numpy()
        chi, p, mad = benford_primer_digito(b)
        # Informativo, FUERA de la familia BH: los acumulados son sumas rodantes (no datos 'naturales'), por lo que
        # Benford rechaza siempre y no dice nada sobre manipulación.
        out["benford_informativo"] = pd.DataFrame([{"chi2": chi, "p_value": p, "MAD": mad,
                                                    "nota": "no concluyente: jackpots rodados"}])

    def _diag():
        out["vif"] = vif(X, nom)
        out["residuos"] = diagnosticos_residuos(ser, X, nom)
        # Los diagnósticos NO entran a la familia BH: p.ej. Jarque-Bera rechaza en sorteos justos porque una
        # suma acotada es platicúrtica por construcción; se reportan solo como información del modelo.

    for n_, f in (("logit_condicional", _logit), ("negbin", _nb), ("cuantilica", _qr), ("liability", _liab),
                  ("terminal", _terminal), ("benford", _benford), ("diagnosticos", _diag)):
        seguro(n_, f)
    r = pd.DataFrame(res)
    r["q_BH"] = fz.bh_qvalues(r["p_value"].astype(float).to_numpy())
    out["resumen"] = r
    return out


if __name__ == "__main__":
    sp = gs.spec(sys.argv[1] if len(sys.argv) > 1 else "Chispazo")
    d = gs.simular_sorteos(sp, 1500, seed=4)
    o = correr_econometria(d, sp)
    print(o["resumen"].to_string())
