#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forensics.py - Detectores forenses (pilares 1-4 de la especificación).

Todos los detectores comparten un contexto `Ctx` (vals, Y, serie estandarizada, bits simétricos, sesiones).
Los p-valores se calibran por Monte Carlo contra sorteos JUSTOS simulados con el mismo N y las mismas
sesiones (no se asumen distribuciones asintóticas, que son dudosas con N pequeño); los que tienen un
test de permutación propio (MMD, Wasserstein, homogeneidad por sesión) lo usan. Al final se aplica
Benjamini-Hochberg a todos los p-valores del lote.

Pilar 1 estadístico/series : chi2 de frecuencias, NIST monobit/runs, CUSUM, STL, ADF, KPSS, matrix profile
Pilar 2 física estadística : Plackett-Luce (MM, con orden) / Bernoulli condicional (sin orden), Takens + RQA
Pilar 3 señales raras       : Higher Criticism, MMD^2, Wasserstein
Pilar 4 información/cripto  : Bandt-Pompe (H,C), Lempel-Ziv-76, CTW, Maurer, Berlekamp-Massey, sesgo modular
"""
import math
import sys
import traceback
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erfc

import audit_db
import games_spec as gs

try:
    import stumpy  # opcional
except Exception:
    stumpy = None
try:
    from statsmodels.tsa.seasonal import STL as _STL  # opcional
except Exception:
    _STL = None


# ----------------------------------------------------------------------------------------------
# Contexto
# ----------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    sp: gs.GameSpec
    vals: np.ndarray      # (N, n)
    Y: np.ndarray         # (N, K)
    ses: np.ndarray       # (N,) código de sesión
    serie: np.ndarray     # (N,) media estandarizada por sorteo
    bits: np.ndarray      # flujo de bits simétrico (0/1)
    cache: dict = field(default_factory=dict)   # resultados costosos compartidos entre detectores


def _serie(vals, sp):
    sig2 = (sp.V ** 2 - 1) / 12.0
    mu = sp.vmin + (sp.V - 1) / 2.0
    var_mean = sig2 / sp.n * ((sp.V - sp.n) / (sp.V - 1) if sp.tipo == "subset" else 1.0)
    return (vals.mean(axis=1) - mu) / math.sqrt(var_mean)


def _bits(vals, serie, sp):
    if sp.tipo == "subset":
        s = serie[np.abs(serie) > 1e-12]
        return (s > 0).astype(np.int8)
    med = sp.vmin + (sp.V - 1) / 2.0
    v = vals.reshape(-1).astype(float)
    v = v[v != med]
    return (v > med).astype(np.int8)


def make_ctx(vals, ses, sp):
    sp = gs.spec(sp)
    vals = np.asarray(vals, dtype=int)
    ser = _serie(vals, sp)
    return Ctx(sp, vals, gs.indicadores(vals, sp), np.asarray(ses, dtype=int), ser, _bits(vals, ser, sp))


def ctx_desde_draws(draws, sp):
    sp = gs.spec(sp)
    return make_ctx(gs.valores(draws, sp), gs.sesion_codes(draws, sp), sp)


def simular_vals(sp, N, rng):
    sp = gs.spec(sp)
    if sp.tipo == "subset":
        r = rng.random((N, sp.V))
        idx = np.argpartition(r, sp.n - 1, axis=1)[:, :sp.n]
        return np.sort(idx, axis=1) + sp.vmin
    return rng.integers(0, sp.V, size=(N, sp.n)) + sp.vmin


# ----------------------------------------------------------------------------------------------
# Pilar 1: estadístico / series de tiempo
# ----------------------------------------------------------------------------------------------
def d_chi2_frecuencias(c):
    N = len(c.vals)
    exp = N * c.sp.p0
    if c.sp.tipo == "subset":
        obs = c.Y.sum(0)
        return float(((obs - exp) ** 2 / exp).sum()), None, "H0: marginales uniformes"
    obs = c.Y.sum(0).reshape(c.sp.n, c.sp.V)
    return float(((obs - exp) ** 2 / exp).sum()), None, "chi2 sobre posiciones x dígitos"


def d_nist_monobit(c):
    b = c.bits
    if len(b) < 20:
        return float("nan"), None, "muestra insuficiente"
    s = abs((2 * b - 1).sum()) / math.sqrt(len(b))
    return float(s), float(erfc(s / math.sqrt(2))), "NIST 2.1 sobre bits simétricos"


def d_nist_runs(c):
    b = c.bits
    n = len(b)
    if n < 20:
        return float("nan"), None, "muestra insuficiente"
    pi = b.mean()
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return float("inf"), 0.0, "falla prueba previa de frecuencia (NIST 2.3)"
    v = 1 + int((b[1:] != b[:-1]).sum())
    p = erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi)))
    return float(v), float(p), "NIST 2.3 (rachas)"


def cusum_max(x):
    s = np.cumsum(x - x.mean() * 0.0)
    return float(np.max(np.abs(s)) / math.sqrt(len(x)))


def d_cusum_deriva(c):
    return cusum_max(c.serie), None, "max|CUSUM|/sqrt(N) de la media estandarizada (deriva en el tiempo)"


def d_cusum_intradia(c):
    """Máximo CUSUM por sesión (deriva específica de un horario/operador)."""
    m = 0.0
    for s in np.unique(c.ses):
        x = c.serie[c.ses == s]
        if len(x) > 20:
            m = max(m, cusum_max(x))
    return m, None, "máx. sobre sesiones de max|CUSUM|"


def _decomp_clasica(x, P):
    n = len(x)
    if n < 3 * P:
        return None
    k = np.ones(P) / P
    tend = np.convolve(x, k, mode="same") if P % 2 else np.convolve(x, np.r_[0.5, np.ones(P - 1), 0.5] / P, mode="same")
    det = x - tend
    est = np.array([np.nanmean(det[i::P]) for i in range(P)])
    est -= est.mean()
    seas = np.resize(est, n)
    return tend, seas, x - tend - seas


def fuerza_estacional(x, P, usar_stl=False):
    if usar_stl and _STL is not None:
        r = _STL(x, period=P, robust=True).fit()
        seas, res = r.seasonal, r.resid
    else:
        d = _decomp_clasica(x, P)
        if d is None:
            return float("nan")
        _, seas, res = d
    return float(max(0.0, 1 - np.var(res) / max(np.var(seas + res), 1e-12)))


def _periodo(sp):
    return len(sp.sesiones) if len(sp.sesiones) > 1 else 3


def d_stl(c):
    P = _periodo(c.sp)
    f = fuerza_estacional(c.serie, P, usar_stl=True)
    return f, None, f"fuerza estacional (P={P}); {'STL robusto' if _STL else 'descomposición clásica (statsmodels no instalado)'}"


def _ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / max(len(y) - X.shape[1], 1)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.clip(np.diag(cov), 1e-300, None))


def adf_stat(x, lags=1):
    dy = np.diff(x)
    y1 = x[:-1]
    n = len(dy) - lags
    cols = [y1[lags:], np.ones(n)] + [dy[lags - j - 1:len(dy) - j - 1] for j in range(lags)]
    X = np.column_stack(cols)
    b, se = _ols(dy[lags:], X)
    return float(b[0] / se[0])


def kpss_stat(x, nlags=None):
    n = len(x)
    e = x - x.mean()
    S = np.cumsum(e)
    nlags = nlags if nlags is not None else int(4 * (n / 100) ** 0.25)
    s2 = e @ e / n
    for l in range(1, nlags + 1):
        s2 += 2 * (1 - l / (nlags + 1)) * (e[l:] @ e[:-l]) / n
    return float((S @ S) / (n ** 2 * s2))


def d_adf(c):
    return adf_stat(c.serie), None, "t de Dickey-Fuller (1 rezago); p por Monte Carlo (cola izquierda no se asume)"


def d_kpss(c):
    return kpss_stat(c.serie), None, "KPSS de nivel; p por Monte Carlo"


def perfil_matriz(x, m):
    """Perfil de matriz (distancia z-normalizada al vecino más cercano no trivial)."""
    if stumpy is not None:
        return np.asarray(stumpy.stump(x.astype(float), m)[:, 0], dtype=float)
    n = len(x) - m + 1
    W = np.lib.stride_tricks.sliding_window_view(x, m)[:n]
    W = (W - W.mean(1, keepdims=True)) / np.clip(W.std(1, keepdims=True), 1e-9, None)
    G = W @ W.T
    D2 = np.clip(2 * m * (1 - G / m), 0, None)
    idx = np.arange(n)
    mask = np.abs(idx[:, None] - idx[None, :]) < max(1, m // 2)
    D2[mask] = np.inf
    return np.sqrt(D2.min(1))


def d_matrix_profile(c, m=8, cap=900):
    x = c.serie[-cap:]
    if len(x) < 4 * m:
        return float("nan"), None, "serie demasiado corta"
    mp = perfil_matriz(x, m)
    return float(np.min(mp)), None, ("stumpy" if stumpy else "implementación numpy (stumpy no instalado)") + \
        "; estadístico = motivo más cercano (menor distancia)"


# ----------------------------------------------------------------------------------------------
# Pilar 2: física estadística
# ----------------------------------------------------------------------------------------------
def plackett_luce_mle(rankings, V, iters=200, tol=1e-9):
    """MLE de pesos de Plackett-Luce por MM (Hunter 2004). rankings: (M, n) índices 0..V-1 en orden de extracción."""
    R = np.asarray(rankings, dtype=int)
    M, n = R.shape
    w = np.ones(V)
    wins = np.bincount(R.ravel(), minlength=V).astype(float)
    avail = np.ones((n, M, V), dtype=bool)
    for j in range(1, n):
        avail[j] = avail[j - 1]
        avail[j][np.arange(M), R[:, j - 1]] = False
    for _ in range(iters):
        D = np.einsum("jmv,v->jm", avail.astype(float), w)
        denom = np.einsum("jmv,jm->v", avail.astype(float), 1.0 / D)
        w_new = wins / np.clip(denom, 1e-300, None)
        w_new /= w_new.sum() / V
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    D = np.einsum("jmv,v->jm", avail.astype(float), w)
    ll = float((np.log(w[R]).sum() - np.log(D).sum()))
    D0 = np.einsum("jmv,v->jm", avail.astype(float), np.ones(V))
    ll0 = float(-np.log(D0).sum())
    return w, ll, ll0


def _esim(w, n):
    """Polinomios simétricos elementales e_0..e_n de w (DP)."""
    e = np.zeros(n + 1)
    e[0] = 1.0
    for x in w:
        e[1:] = e[1:] + x * e[:-1]
    return e


def pesos_bernoulli_condicional(freq, n, iters=500, tol=1e-10):
    """Escalado iterativo: pesos w tales que las probabilidades de inclusión del muestreo de Bernoulli
    condicional (n de V) igualan las frecuencias empíricas freq (suman n). Modelo exponencial: P(S) ∝ Π w_i."""
    V = len(freq)
    w = np.ones(V)
    for _ in range(iters):
        e = _esim(w, n)
        pi = np.array([w[i] * _esim(np.delete(w, i), n - 1)[n - 1] / e[n] for i in range(V)])
        wn = w * freq / np.clip(pi, 1e-300, None)
        wn /= wn.sum() / V
        if np.max(np.abs(wn - w)) < tol:
            w = wn
            break
        w = wn
    return w


def d_bola_pesos(c):
    """
    Esferas con pesos distintos (sesgo mecánico). Subset: LRT del modelo de Bernoulli condicional (orden de
    extracción NO observado, por eso no es Plackett-Luce estricto) contra uniforme; df=V-1.
    Posicional: LRT multinomial por posición.
    """
    sp, N = c.sp, len(c.vals)
    if sp.tipo == "subset":
        f = c.Y.mean(0) * sp.n / max(c.Y.mean(0).sum(), 1e-12)
        w = pesos_bernoulli_condicional(np.clip(f, 1e-6, None), sp.n)
        e = _esim(w, sp.n)
        e0 = _esim(np.ones(sp.V), sp.n)
        lrt = 2 * (float((c.Y.sum(0) * np.log(w)).sum()) - N * (math.log(e[sp.n]) - math.log(e0[sp.n])))
        return float(max(lrt, 0.0)), None, "LRT Bernoulli condicional (pesos por esfera)"
    obs = c.Y.sum(0).reshape(sp.n, sp.V)
    lrt = 2 * float((obs[obs > 0] * np.log(obs[obs > 0] / (N / sp.V))).sum())
    return float(lrt), None, "LRT multinomial por posición"


def embebido(x, m=3, tau=1):
    n = len(x) - (m - 1) * tau
    return np.column_stack([x[i * tau:i * tau + n] for i in range(m)])


def rqa(x, m=3, tau=1, pct=15, lmin=2):
    E = embebido(x, m, tau)
    D = np.max(np.abs(E[:, None, :] - E[None, :, :]), axis=2)
    eps = np.percentile(D, pct)
    R = D <= eps
    np.fill_diagonal(R, False)
    n = len(R)
    tot = R.sum()
    if tot == 0:
        return 0.0, 0.0

    def en_lineas(runs_iter):
        s = 0
        for v in runs_iter:
            if not v.any():
                continue
            d = np.diff(np.r_[0, v.astype(np.int8), 0])
            st, en = np.where(d == 1)[0], np.where(d == -1)[0]
            ln = en - st
            s += ln[ln >= lmin].sum()
        return s
    diag = en_lineas(np.diagonal(R, k) for k in range(1, n))
    vert = en_lineas(R[:, j] for j in range(n))
    return float(2 * diag / tot), float(vert / tot)


def _rqa_cache(c, cap=500):
    """RQA (DET, LAM) se calcula una sola vez por pasada: una única matriz de distancias."""
    k = ("rqa", cap)
    if k not in c.cache:
        c.cache[k] = rqa(c.serie[-cap:])
    return c.cache[k]


def d_rqa_det(c, cap=500):
    det, lam = _rqa_cache(c, cap)
    return det, None, f"DET de RQA (Takens m=3,tau=1); LAM={lam:.3f}"


def d_rqa_lam(c, cap=500):
    det, lam = _rqa_cache(c, cap)
    return lam, None, f"LAM de RQA (laminaridad); DET={det:.3f}"


# ----------------------------------------------------------------------------------------------
# Pilar 3: señales raras / distancias entre distribuciones
# ----------------------------------------------------------------------------------------------
def higher_criticism(z):
    p = np.sort(2 * stats.norm.sf(np.abs(z)))
    K = len(p)
    i = np.arange(1, K + 1)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    hc = np.sqrt(K) * (i / K - pc) / np.sqrt(pc * (1 - pc))
    return float(hc[: max(1, K // 2)].max())


def d_higher_criticism(c):
    N = len(c.vals)
    p0 = c.sp.p0
    z = (c.Y.sum(0) - N * p0) / math.sqrt(N * p0 * (1 - p0))
    return higher_criticism(z), None, "HC* (Donoho-Jin) sobre z de cada salida"


def _rbf(X, med=None):
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    if med is None:
        med = np.median(D2[D2 > 0]) if (D2 > 0).any() else 1.0
    return np.exp(-D2 / med)


def mmd2_u(K, idx_a, idx_b):
    a, b = len(idx_a), len(idx_b)
    Kaa, Kbb, Kab = K[np.ix_(idx_a, idx_a)], K[np.ix_(idx_b, idx_b)], K[np.ix_(idx_a, idx_b)]
    return float((Kaa.sum() - np.trace(Kaa)) / (a * (a - 1)) + (Kbb.sum() - np.trace(Kbb)) / (b * (b - 1))
                 - 2 * Kab.mean())


def d_mmd(c, cap=500, perms=200, seed=0):
    """MMD^2 insesgado entre primera y segunda mitad (cambio de régimen). p por permutación."""
    rng = np.random.default_rng(seed)
    Y = c.Y[-cap:]
    n = len(Y)
    if n < 40:
        return float("nan"), None, "muestra insuficiente"
    K = _rbf(Y)
    h = n // 2
    base = np.arange(n)
    obs = mmd2_u(K, base[:h], base[h:2 * h])
    cnt = 0
    for _ in range(perms):
        pm = rng.permutation(n)
        cnt += mmd2_u(K, pm[:h], pm[h:2 * h]) >= obs
    return obs, float((1 + cnt) / (perms + 1)), "MMD^2 RBF (mediana), permutación"


def d_wasserstein_sesiones(c, perms=300, seed=0):
    """Máx. distancia de Wasserstein-1 entre la distribución de la media estandarizada de cada sesión y la
    del resto. Con 1 sola sesión compara primera vs segunda mitad. p por permutación de etiquetas."""
    rng = np.random.default_rng(seed)
    x, s = c.serie, c.ses
    if len(np.unique(s)) < 2:
        s = (np.arange(len(x)) >= len(x) // 2).astype(int)
    labs = np.unique(s)

    def estad(lab):
        return max(stats.wasserstein_distance(x[lab == l], x[lab != l]) for l in labs
                   if (lab == l).sum() > 5 and (lab != l).sum() > 5)
    obs = estad(s)
    cnt = sum(estad(rng.permutation(s)) >= obs for _ in range(perms))
    return float(obs), float((1 + cnt) / (perms + 1)), "W1 máx. entre sesión y resto, permutación"


def d_homogeneidad_sesion(c, perms=500, seed=0):
    """Homogeneidad de las frecuencias entre sesiones (deriva intradía / operador). p por permutación."""
    if len(np.unique(c.ses)) < 2:
        return float("nan"), None, "una sola sesión: no aplica"
    rng = np.random.default_rng(seed)
    S = np.unique(c.ses)
    p0 = c.sp.p0

    def estad(lab):
        tot = 0.0
        for s in S:
            m = lab == s
            ns = m.sum()
            tot += ns * (((c.Y[m].mean(0) - c.Y.mean(0)) ** 2) / (p0 * (1 - p0))).sum()
        return tot
    obs = estad(c.ses)
    cnt = sum(estad(rng.permutation(c.ses)) >= obs for _ in range(perms))
    return float(obs), float((1 + cnt) / (perms + 1)), "chi2 sesión x salida, permutación"


# ----------------------------------------------------------------------------------------------
# Pilar 4: teoría de la información y criptoanálisis
# ----------------------------------------------------------------------------------------------
def patrones_ordinales(x, d=4, tau=1):
    n = len(x) - (d - 1) * tau
    M = np.column_stack([x[i * tau:i * tau + n] for i in range(d)])
    codes = np.argsort(np.argsort(M, axis=1, kind="stable"), axis=1, kind="stable")
    key = (codes * (d ** np.arange(d))).sum(1)
    _, cnt = np.unique(key, return_counts=True)
    return cnt


def bandt_pompe(x, d=4):
    """(H, C): entropía de permutación normalizada y complejidad estadística (Rosso et al.)."""
    cnt = patrones_ordinales(x, d)
    Nf = math.factorial(d)
    p = np.zeros(Nf)
    p[:len(cnt)] = cnt / cnt.sum()
    pn = p[p > 0]
    H = float(-(pn * np.log(pn)).sum() / math.log(Nf))
    u = np.full(Nf, 1 / Nf)
    m = (p + u) / 2

    def S(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()
    JS = S(m) - S(p) / 2 - S(u) / 2
    Q0 = -2 / ((Nf + 1) / Nf * math.log(Nf + 1) - 2 * math.log(2 * Nf) + math.log(Nf))
    return H, float(Q0 * JS * H)


def d_bandt_pompe(c):
    H, C = bandt_pompe(c.serie)
    return H, None, f"entropía de permutación H (d=4); complejidad C={C:.5f}"


def lz76(bits):
    """Complejidad de Lempel-Ziv 1976 (algoritmo de Kaspar-Schuster), normalizada por n/log2(n)."""
    s = "".join(map(str, bits.tolist()))
    n = len(s)
    i, k, l, c, k_max = 0, 1, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            k_max = max(k, k_max)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c * math.log2(n) / n


def d_lz76(c, cap=6000):
    b = c.bits[-cap:]
    if len(b) < 50:
        return float("nan"), None, "flujo corto"
    return float(lz76(b)), None, "LZ76 normalizada (≈1 en aleatorio)"


def ctw_bits_por_simbolo(bits, D=6):
    """Longitud de código CTW binario (bits/símbolo). <1 indica compresibilidad (estructura)."""
    x = [int(v) for v in bits]
    n = len(x)
    if n <= D + 1:
        return float("nan")
    nodos = {}

    def nodo(ctx):
        if ctx not in nodos:
            nodos[ctx] = [0, 0, 0.0, 0.0]  # a, b, log_pe, log_pw
        return nodos[ctx]
    for t in range(D, n):
        sym = x[t]
        past = x[t - D:t][::-1]  # más reciente primero
        for d in range(D, -1, -1):
            nd = nodo(tuple(past[:d]))
            cnt = nd[sym]
            nd[2] += math.log((cnt + 0.5) / (nd[0] + nd[1] + 1.0))
            nd[sym] += 1
            if d == D:
                nd[3] = nd[2]
            else:
                c0 = nodos.get(tuple(past[:d]) + (0,))
                c1 = nodos.get(tuple(past[:d]) + (1,))
                lc = (c0[3] if c0 else 0.0) + (c1[3] if c1 else 0.0)
                a, b = nd[2], lc
                m = max(a, b)
                nd[3] = m + math.log(0.5 * math.exp(a - m) + 0.5 * math.exp(b - m))
    return float(-nodos[()][3] / ((n - D) * math.log(2)))


def d_ctw(c, cap=3000):
    b = c.bits[-cap:]
    return ctw_bits_por_simbolo(b), None, "CTW profundidad 6 (bits/símbolo; <1 = compresible)"


def maurer(bits, L=3, Q=None):
    b = np.asarray(bits, dtype=int)
    nb = len(b) // L
    Q = Q or 10 * 2 ** L
    if nb < Q + 40:                  # necesita Q bloques de inicialización y al menos 40 de prueba
        return float("nan")
    blocks = (b[:nb * L].reshape(nb, L) * (2 ** np.arange(L))).sum(1)
    last = {}
    for i in range(Q):
        last[int(blocks[i])] = i
    tot = 0.0
    for i in range(Q, nb):
        v = int(blocks[i])
        tot += math.log2(i - last[v]) if v in last else math.log2(i + 1)
        last[v] = i
    return float(tot / (nb - Q))


def d_maurer(c):
    return maurer(c.bits), None, "estadístico universal de Maurer (L=3), p por MC (muestra pequeña)"


def berlekamp_massey(bits):
    s = [int(v) for v in bits]
    n = len(s)
    C, B = [1] + [0] * n, [1] + [0] * n
    L, m = 0, -1
    for i in range(n):
        d = s[i]
        for j in range(1, L + 1):
            d ^= C[j] & s[i - j]
        if d:
            T = C[:]
            for j in range(0, n - i + m):
                if i - m + j < n + 1:
                    C[i - m + j] ^= B[j]
            if L <= i // 2:
                L, m, B = i + 1 - L, i, T
    return L


def d_berlekamp(c, cap=800):
    b = c.bits[-cap:]
    if len(b) < 40:
        return float("nan"), None, "flujo corto"
    L = berlekamp_massey(b)
    return float(abs(L - len(b) / 2)), None, f"|L - n/2| con L={L} (complejidad lineal; esperado ≈ n/2)"


def sesgo_modular_prob(sp):
    """Si el generador reduce un entero uniforme de 2^m a V con `%`, los primeros r=2^m mod V valores
    tienen probabilidad 2/2^m·(2^m//V... ) mayor. Devuelve (r, p_valor_en_primeros_r_bajo_sesgo, p_justo)."""
    V = sp.V
    m = math.ceil(math.log2(V))
    M = 2 ** m
    r = M % V
    if r == 0:
        return 0, 0.0, 0.0
    q = M // V
    p_sesgo = r * (q + 1) / M      # prob. de caer en los primeros r valores
    return r, p_sesgo, r / V


def d_sesgo_modular(c):
    sp = c.sp
    r, pb, p0 = sesgo_modular_prob(sp)
    if r == 0:
        return 0.0, 1.0, "V potencia de 2: no hay sesgo modular posible"
    v = c.vals.reshape(-1) - sp.vmin
    k = int((v < r).sum())
    n = len(v)
    ll_b = k * math.log(pb) + (n - k) * math.log(1 - pb)
    ll_0 = k * math.log(p0) + (n - k) * math.log(1 - p0)
    p = float(stats.binomtest(k, n, p0, alternative="greater").pvalue)
    return float(ll_b - ll_0), p, (f"log-BF(sesgo modular vs justo)={ll_b - ll_0:.2f}; "
                                    f"P(primeros {r} valores): obs={k / n:.4f}, justo={p0:.4f}, sesgado={pb:.4f}")


# ----------------------------------------------------------------------------------------------
# Registro de detectores y calibración Monte Carlo
# ----------------------------------------------------------------------------------------------
DETECTORES = [
    # (nombre, pilar, función, pesado, cola)  cola: 'right' (grande=anómalo), 'left' (pequeño=anómalo), 'two'
    ("chi2_frecuencias", "1_estadistico", d_chi2_frecuencias, False, "right"),
    ("nist_monobit", "1_estadistico", d_nist_monobit, False, "two"),
    ("nist_runs", "1_estadistico", d_nist_runs, False, "two"),
    ("cusum_deriva", "1_estadistico", d_cusum_deriva, False, "right"),
    ("cusum_intradia", "1_estadistico", d_cusum_intradia, False, "right"),
    ("stl_fuerza_estacional", "1_estadistico", d_stl, False, "right"),
    ("adf_tstat", "1_estadistico", d_adf, False, "left"),
    ("kpss_stat", "1_estadistico", d_kpss, False, "right"),
    ("matrix_profile_motivo", "1_estadistico", d_matrix_profile, True, "left"),
    ("esferas_pesos_LRT", "2_fisica_estadistica", d_bola_pesos, False, "right"),
    ("rqa_DET", "2_fisica_estadistica", d_rqa_det, True, "two"),
    ("rqa_LAM", "2_fisica_estadistica", d_rqa_lam, True, "two"),
    ("higher_criticism", "3_senal_rara", d_higher_criticism, False, "right"),
    ("mmd2_mitades", "3_senal_rara", d_mmd, True, "right"),
    ("wasserstein_sesiones", "3_senal_rara", d_wasserstein_sesiones, True, "right"),
    ("homogeneidad_sesiones", "3_senal_rara", d_homogeneidad_sesion, True, "right"),
    ("bandt_pompe_H", "4_info_cripto", d_bandt_pompe, False, "two"),
    ("lempel_ziv_76", "4_info_cripto", d_lz76, False, "two"),
    ("ctw_bits", "4_info_cripto", d_ctw, True, "left"),
    ("maurer", "4_info_cripto", d_maurer, False, "two"),
    ("berlekamp_massey", "4_info_cripto", d_berlekamp, True, "two"),
    ("sesgo_modular", "4_info_cripto", d_sesgo_modular, False, "right"),
]


COLA_SUPERIOR_GAMMA = {"chi2_frecuencias", "esferas_pesos_LRT"}


def pvalor_mc(z, obs, cola):
    """p-valor Monte Carlo con corrección +1 contra la nula simulada z. cola: 'right' (grande = anómalo),
    'left' (pequeño = anómalo) o 'two' (distancia a la media nula)."""
    z = np.asarray(z, float)
    if cola == "right":
        return (1 + (z >= obs).sum()) / (len(z) + 1)
    if cola == "left":
        return (1 + (z <= obs).sum()) / (len(z) + 1)
    if cola == "two":
        m = z.mean()
        return (1 + (np.abs(z - m) >= abs(obs - m)).sum()) / (len(z) + 1)
    raise ValueError(f"cola desconocida: {cola}")


def bh_qvalues(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv)
    out[o] = np.clip(r, 0, 1)
    q[ok] = out
    return q


def correr_forense(draws, sp, B=100, seed=0, incluir_pesados=True, db=audit_db.DB_DEFECTO, verbose=False):
    """
    Ejecuta todos los detectores sobre `draws`. Devuelve DataFrame: detector, pilar, estadistico, p_value,
    p_metodo, q_BH, nota. Cualquier excepción de un detector se registra (traceback en stderr + error_logs)
    y el detector aparece con nota 'ERROR' sin detener el lote.
    """
    sp = gs.spec(sp)
    ctx = ctx_desde_draws(draws, sp)
    N = len(ctx.vals)
    rng = np.random.default_rng(seed)
    B_pes = max(19, B // 5)
    filas, mc_needed = [], []
    for nombre, pilar, fn, pesado, cola in DETECTORES:
        if pesado and not incluir_pesados:
            continue
        try:
            est, p, nota = fn(ctx)
            filas.append({"detector": nombre, "pilar": pilar, "estadistico": est, "p_value": p,
                          "p_metodo": "permutación/analítico" if p is not None else "", "nota": nota,
                          "_pesado": pesado, "_cola": cola})
            if p is None and not (isinstance(est, float) and math.isnan(est)):
                mc_needed.append(len(filas) - 1)
        except Exception as e:
            audit_db.log_error(f"forensics:{nombre}", e, db)
            filas.append({"detector": nombre, "pilar": pilar, "estadistico": float("nan"), "p_value": None,
                          "p_metodo": "", "nota": f"ERROR {type(e).__name__}: {e}", "_pesado": pesado,
                          "_cola": cola})
    if mc_needed:
        nulas = {i: [] for i in mc_needed}
        for b in range(B):
            cb = make_ctx(simular_vals(sp, N, rng), ctx.ses, sp)
            for i in mc_needed:
                if filas[i]["_pesado"] and b >= B_pes:
                    continue
                try:
                    nulas[i].append(DETECTORES[_idx(filas[i]["detector"])][2](cb)[0])
                except Exception as e:
                    audit_db.log_error(f"forensics_mc:{filas[i]['detector']}", e, db, mostrar=(b == 0))
        for i in mc_needed:
            z = np.array([v for v in nulas[i] if np.isfinite(v)], float)
            if len(z) >= 19:
                obs = filas[i]["estadistico"]
                cola_i = filas[i]["_cola"]
                pv = pvalor_mc(z, obs, cola_i)
                filas[i]["p_value"] = float(pv)
                filas[i]["p_metodo"] = f"MC justo B={len(z)} cola={cola_i}"
                if filas[i]["detector"] in COLA_SUPERIOR_GAMMA and z.var() > 0:
                    # sumas de cuadrados: cola superior con gamma ajustada por momentos a la nula MC
                    # (evita que p mínimo = 1/(B+1) impida detectar bajo BH)
                    k, th = z.mean() ** 2 / z.var(), z.var() / z.mean()
                    filas[i]["p_value"] = float(stats.gamma.sf(filas[i]["estadistico"], k, scale=th))
                    filas[i]["p_metodo"] = f"MC B={len(z)} + gamma(momentos)"
            else:
                filas[i]["nota"] += " | MC insuficiente"
    df = pd.DataFrame(filas).drop(columns=["_pesado", "_cola"])
    df["q_BH"] = bh_qvalues(df["p_value"].astype(float).to_numpy())
    df.attrs["juego"] = sp.clave
    df.attrs["N"] = N
    return df


def _idx(nombre):
    for i, d in enumerate(DETECTORES):
        if d[0] == nombre:
            return i
    raise KeyError(nombre)


if __name__ == "__main__":
    sp = gs.spec(sys.argv[1] if len(sys.argv) > 1 else "Chispazo")
    d = gs.simular_sorteos(sp, 800, seed=1)
    print(correr_forense(d, sp, B=40).to_string())
