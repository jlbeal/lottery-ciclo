#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
signal_discovery.py - LOTTERY 3.0: Signal Discovery Engine.

Tres bloques, todos calibrados contra el nulo físico EXACTO del juego (nulo_fisico.generar_lotes):

  1) Conditional Randomization Tests (CRT) sobre independencia condicional X ⊥ Y | Z. Bajo el mecanismo nulo los sorteos
     son intercambiables, así que condicionar en Z = (marginales fijas) se implementa re-muestreando por permutación del
     orden de los sorteos, por intercambios "curveball" (márgenes fila/columna fijos) o por permutación de etiquetas.
  2) Scan statistics: razón de verosimilitud de ventana móvil (Kulldorff/Bernoulli) para ventanas w ∈ {15,30,60,100},
     con el MÁXIMO sobre números y ventanas calibrado por MaxT (Westfall-Young) contra el simulador nulo.
  3) SignalDiscoveryEngine: generación de hipótesis -> descubrimiento (sobre el 60% inicial) -> contraste nulo Monte Carlo
     -> multiplicidad (MaxT/BH/BY) -> refutación temporal (holdout + estabilidad) -> registro en SQLite. Estados:
     DESCARTADA | EXPLORATORIA_PENDIENTE | INESTABLE | CONFIRMADA_PROSPECTIVA. Nada se llama CONFIRMADA_PROSPECTIVA salvo
     que se replique en sorteos POSTERIORES al registro (`evaluar_prospectivas`), con un único contraste prefijado.

Esto NO predice: una hipótesis confirmada sería evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y
periodos, y solo una ventaja medible fuera de muestra (Capa 4) justificaría apostar distinto de uniforme.
"""
import json
import math

import numpy as np
from scipy import stats

import games_spec as gs
import multiplicidad as mu
import nulo_fisico as nf

ESTADOS = ("DESCARTADA", "EXPLORATORIA_PENDIENTE", "INESTABLE", "CONFIRMADA_PROSPECTIVA")
NIVELES = ("DISCOVERED", "EXPLORATORY", "STATISTICALLY_SIGNIFICANT", "MULTIPLICITY_ADJUSTED",
           "OUT_OF_SAMPLE_VALIDATED", "PROSPECTIVELY_REPLICATED", "REJECTED", "EXPIRED")
VENTANAS = (15, 30, 60, 100)


# ----------------------------------------------------------------------------------------------
# Utilidades de efecto y potencia
# ----------------------------------------------------------------------------------------------
def _kl_bin(f, p0):
    f = min(max(f, 1e-12), 1 - 1e-12)
    return f * math.log(f / p0) + (1 - f) * math.log((1 - f) / (1 - p0))


def efecto_frecuencia(c, n, p0, alpha=0.05):
    """Tamaño de efecto de c éxitos en n ensayos frente a p0: exceso relativo, odds ratio, KL (nats), IC Wilson."""
    f = c / n if n else float("nan")
    lo, hi = _wilson(c, n, alpha)
    orr = (f / (1 - f)) / (p0 / (1 - p0)) if 0 < f < 1 else float("nan")
    return {"frec": f, "exceso_relativo": f / p0 - 1, "odds_ratio": orr, "KL_nats": _kl_bin(f, p0),
            "IC95": (lo, hi)}


def _wilson(c, n, alpha=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.isf(alpha / 2)
    f = c / n
    den = 1 + z * z / n
    cen = (f + z * z / (2 * n)) / den
    hw = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / den
    return (cen - hw, cen + hw)


def potencia_z(n, p0, p1, alpha):
    """Potencia del contraste z unilateral de H0: p=p0 cuando el verdadero es p1, tamaño alpha, n ensayos."""
    if n <= 0:
        return float("nan")
    se0, se1 = math.sqrt(p0 * (1 - p0) / n), math.sqrt(p1 * (1 - p1) / n)
    zc = stats.norm.isf(alpha)
    return float(stats.norm.sf((zc * se0 - (p1 - p0)) / se1))


def efecto_minimo_detectable(n, p0, alpha, potencia=0.8):
    """Menor p1 > p0 detectable con la potencia dada (bisección). alpha ya ajustado por multiplicidad."""
    lo, hi = p0, min(1 - 1e-9, p0 + 10 * math.sqrt(p0 * (1 - p0) / n) + 1e-6)
    if potencia_z(n, p0, hi, alpha) < potencia:
        return float("nan")
    for _ in range(60):
        mid = (lo + hi) / 2
        if potencia_z(n, p0, mid, alpha) < potencia:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------------------------------
# 1) Conditional Randomization Tests
# ----------------------------------------------------------------------------------------------
def _ewma_pasado(Y, vida):
    """X_t = media móvil exponencial de Y SOLO con sorteos < t (sin fuga). (N,K)."""
    a = 1.0 - math.exp(-1.0 / vida)
    X = np.zeros_like(Y)
    e = np.full(Y.shape[1], Y[:1].mean())
    for t in range(len(Y)):
        X[t] = e
        e = (1 - a) * e + a * Y[t]
    return X


def _gap_pasado(Y):
    """Sorteos transcurridos desde la última aparición, calculado solo con el pasado. (N,K)."""
    N, K = Y.shape
    G = np.zeros((N, K))
    ult = np.full(K, -1.0)
    for t in range(N):
        G[t] = np.where(ult < 0, t + 1, t - ult)
        ult = np.where(Y[t] > 0, t, ult)
    return G


def _stat_parcial(Y, X, burn):
    """Σ_k r_k², r_k = correlación de Pearson entre Y[:,k] y X[:,k] tras centrar por número (controla la frecuencia
    global Z_k, que es constante en t y por tanto queda fija bajo toda permutación del orden)."""
    y = Y[burn:] - Y[burn:].mean(0)
    x = X[burn:] - X[burn:].mean(0)
    den = np.sqrt((y * y).sum(0) * (x * x).sum(0))
    r = np.where(den > 0, (y * x).sum(0) / np.where(den > 0, den, 1), 0.0)
    return float((r * r).sum()), r


def _crt_orden(Y, fx, B, seed, burn):
    rng = np.random.default_rng(seed)
    obs, r = _stat_parcial(Y, fx(Y), burn)
    nul = np.empty(B)
    for b in range(B):
        Yp = Y[rng.permutation(len(Y))]
        nul[b] = _stat_parcial(Yp, fx(Yp), burn)[0]
    p = float((1 + (nul >= obs).sum()) / (B + 1))
    return {"estadistico": obs, "p": p, "nula_media": float(nul.mean()), "nula_sd": float(nul.std(ddof=1)),
            "z_vs_nula": float((obs - nul.mean()) / (nul.std(ddof=1) + 1e-12)), "r_por_salida": r, "B": B}


def crt_ewma_dado_frecuencia(draws, sp, vida=50, B=200, seed=0, burn=60):
    """¿La frecuencia RECIENTE (EWMA, solo pasado) aporta información sobre la aparición actual tras controlar la
    frecuencia histórica global? H0: sorteos intercambiables (se re-muestrea el orden de los sorteos)."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    r = _crt_orden(Y, lambda Z: _ewma_pasado(Z, vida), B, seed, burn)
    r["pregunta"] = "¿EWMA aporta señal tras controlar la frecuencia histórica?"
    return r


def crt_gap_dado_frecuencia(draws, sp, B=200, seed=0, burn=60):
    """¿El rezago (gap) aporta información independiente de la frecuencia? Mismo esquema condicional."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    r = _crt_orden(Y, _gap_pasado, B, seed, burn)
    r["pregunta"] = "¿Los gaps aportan información independiente de la frecuencia?"
    return r


def _curveball(filas, K, n_trades, rng):
    """Intercambio curveball sobre una matriz binaria dada como lista de conjuntos (preserva márgenes de fila y columna)."""
    N = len(filas)
    for _ in range(n_trades):
        a, b = rng.integers(0, N, 2)
        if a == b:
            continue
        A, Bs = filas[a], filas[b]
        solo_a, solo_b = A - Bs, Bs - A
        if not solo_a or not solo_b:
            continue
        union = list(solo_a | solo_b)
        rng.shuffle(union)
        sa = len(solo_a)
        comun = A & Bs
        filas[a] = comun | set(union[:sa])
        filas[b] = comun | set(union[sa:])
    return filas


def _stat_pares(C, f, N):
    """Σ_{i<j} (C_ij - E_ij)² / E_ij con E_ij = f_i f_j / N (esperado bajo independencia de márgenes)."""
    E = np.outer(f, f) / N
    iu = np.triu_indices(len(f), 1)
    e = E[iu]
    return float(((C[iu] - e) ** 2 / np.maximum(e, 1e-9)).sum())


def crt_pares_dado_marginales(draws, sp, B=100, seed=0, trades_por_sorteo=5):
    """¿Los pares frecuentes tienen interacción propia o son consecuencia de las frecuencias marginales? Se condiciona
    en márgenes de fila (n por sorteo) y de columna (frecuencia de cada número) con intercambios curveball."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"aplica": False, "nota": "los pares solo se definen en juegos de subconjunto"}
    vals = gs.valores(draws, sp) - sp.vmin
    N, K = len(vals), sp.V
    filas = [set(map(int, r)) for r in vals]

    def stat(fs):
        Y = np.zeros((N, K))
        for i, s in enumerate(fs):
            Y[i, list(s)] = 1
        return _stat_pares(Y.T @ Y, Y.sum(0), N)
    obs = stat(filas)
    rng = np.random.default_rng(seed)
    nul = np.empty(B)
    base = [set(s) for s in filas]
    for b in range(B):
        base = _curveball(base, K, trades_por_sorteo * N, rng)          # cadena: cada réplica continúa la anterior
        nul[b] = stat(base)
    p = float((1 + (nul >= obs).sum()) / (B + 1))
    return {"aplica": True, "estadistico": obs, "p": p, "nula_media": float(nul.mean()), "nula_sd": float(nul.std(ddof=1)),
            "z_vs_nula": float((obs - nul.mean()) / (nul.std(ddof=1) + 1e-12)), "B": B,
            "pregunta": "¿Los pares tienen interacción propia más allá de las frecuencias marginales?"}


def _chi2_tabla(T):
    E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
    return float(((T - E) ** 2 / np.maximum(E, 1e-9)).sum())


def crt_numero_posicion_sesion(draws, sp, B=300, seed=0):
    """Interacción número×sesión (permutando etiquetas de sesión, que fija los márgenes) y número×posición en juegos
    posicionales (permutando posiciones dentro de cada sorteo). Devuelve {'sesion': {...}, 'posicion': {...}}."""
    sp = gs.spec(sp)
    rng = np.random.default_rng(seed)
    vals = gs.valores(draws, sp) - sp.vmin
    out = {"pregunta": "¿Existe interacción número × posición × sesión?"}
    S = gs.sesion_codes(draws, sp)
    ns = int(S.max()) + 1
    if ns > 1 and (np.bincount(S) > 0).sum() > 1:
        Yc = gs.indicadores(draws, sp)
        K = Yc.shape[1]
        oh = np.eye(ns)[S]
        obs = _chi2_tabla(oh.T @ Yc + 1e-9)
        nul = np.array([_chi2_tabla(oh[rng.permutation(len(S))].T @ Yc + 1e-9) for _ in range(B)])
        out["sesion"] = {"aplica": True, "estadistico": obs, "p": float((1 + (nul >= obs).sum()) / (B + 1)),
                         "z_vs_nula": float((obs - nul.mean()) / (nul.std(ddof=1) + 1e-12)), "B": B}
    else:
        out["sesion"] = {"aplica": False, "nota": "el juego tiene una sola sesión en los datos"}
    if sp.tipo == "posicional":
        T = np.zeros((sp.n, sp.V))
        for j in range(sp.n):
            T[j] = np.bincount(vals[:, j], minlength=sp.V)
        obs = _chi2_tabla(T + 1e-9)
        nul = np.empty(B)
        for b in range(B):
            Tb = np.zeros((sp.n, sp.V))
            P = np.argsort(rng.random(vals.shape), axis=1)                # permutación de posiciones por sorteo
            vp = np.take_along_axis(vals, P, axis=1)
            for j in range(sp.n):
                Tb[j] = np.bincount(vp[:, j], minlength=sp.V)
            nul[b] = _chi2_tabla(Tb + 1e-9)
        out["posicion"] = {"aplica": True, "estadistico": obs, "p": float((1 + (nul >= obs).sum()) / (B + 1)),
                           "z_vs_nula": float((obs - nul.mean()) / (nul.std(ddof=1) + 1e-12)), "B": B}
    else:
        out["posicion"] = {"aplica": False, "nota": "en juegos de subconjunto el orden de extracción no se conserva"}
    return out


# ----------------------------------------------------------------------------------------------
# 2) Scan statistics (LR de ventana móvil, Kulldorff-Bernoulli) con MaxT
# ----------------------------------------------------------------------------------------------
def _lr_bernoulli(c, w, p0):
    """LR de exceso: c éxitos en w ensayos vs p0 (0 si c/w <= p0). Vectorizado."""
    c = np.asarray(c, float)
    cc = np.clip(c, 1e-12, w - 1e-12)
    lr = cc * np.log(cc / (w * p0)) + (w - cc) * np.log((w - cc) / (w * (1 - p0)))
    return np.where(c > w * p0, lr, 0.0)


def scan_por_salida(Y, p0, ventanas=VENTANAS):
    """(K,) máximo de LR sobre ventanas y posiciones para cada salida; además argmax (ventana, inicio) y LR por ventana."""
    N, K = Y.shape
    cs = np.vstack([np.zeros((1, K)), np.cumsum(Y, axis=0)])
    mejor = np.zeros(K)
    arg = np.zeros((K, 2), dtype=int)
    for w in ventanas:
        if w >= N:
            continue
        c = cs[w:] - cs[:-w]                                   # (N-w+1, K)
        lr = _lr_bernoulli(c, w, p0)
        t = lr.argmax(0)
        m = lr[t, np.arange(K)]
        mej = m > mejor
        mejor = np.where(mej, m, mejor)
        arg[mej, 0] = w
        arg[mej, 1] = t[mej]
    return mejor, arg


def scan_multivariado(Y, p0, ventanas=VENTANAS):
    """Σ_k LR_k máximo sobre ventanas/posiciones (anomalía conjunta de todas las salidas). Devuelve (valor, w, inicio)."""
    N, K = Y.shape
    cs = np.vstack([np.zeros((1, K)), np.cumsum(Y, axis=0)])
    best = (0.0, 0, 0)
    for w in ventanas:
        if w >= N:
            continue
        lr = _lr_bernoulli(cs[w:] - cs[:-w], w, p0).sum(1)
        t = int(lr.argmax())
        if lr[t] > best[0]:
            best = (float(lr[t]), w, t)
    return best


def _nula_scan(sp, N, B, seed, ventanas, dispositivo="numpy"):
    lotes = nf.generar_lotes(sp, B, N, seed=seed, dispositivo=dispositivo)
    P = np.empty((B, sp.K))
    M = np.empty(B)
    for b in range(B):
        Yb = gs.indicadores(lotes[b], sp)
        P[b], _ = scan_por_salida(Yb, sp.p0, ventanas)
        M[b] = scan_multivariado(Yb, sp.p0, ventanas)[0]
    return P, M


def correr_scan(draws, sp, B=200, seed=0, ventanas=VENTANAS, dispositivo="numpy", alpha=0.05):
    """
    Scan completo. Devuelve dict: tabla (una fila por salida con LR, ventana, concurso inicial, exceso relativo, p MaxT
    de Westfall-Young), global_max {valor, p}, multivariado {valor, ventana, p}. El MaxT cubre TODAS las salidas y
    ventanas examinadas: es el p del problema de búsqueda múltiple de ventanas.
    """
    import pandas as pd
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    N, K = Y.shape
    vent = tuple(w for w in ventanas if w < N)
    if not vent:
        raise ValueError(f"muy pocos sorteos ({N}) para las ventanas {ventanas}")
    obs, arg = scan_por_salida(Y, sp.p0, vent)
    mv = scan_multivariado(Y, sp.p0, vent)
    Pn, Mn = _nula_scan(sp, N, B, seed, vent, dispositivo)
    padj = mu.westfall_young_maxT(obs, Pn)
    p_glob = float((1 + (Pn.max(1) >= obs.max()).sum()) / (B + 1))
    conc = draws["concurso"].to_numpy()
    filas = []
    for k in range(K):
        w, t = int(arg[k, 0]), int(arg[k, 1])
        c = int(Y[t:t + w, k].sum()) if w else 0
        filas.append({"salida": k, "ventana": w, "concurso_ini": int(conc[t]) if w else None,
                      "concurso_fin": int(conc[min(t + w - 1, N - 1)]) if w else None,
                      "LR": float(obs[k]), "frec_ventana": c / w if w else float("nan"),
                      "exceso_relativo": (c / w) / sp.p0 - 1 if w else float("nan"), "p_maxT": float(padj[k])})
    tabla = pd.DataFrame(filas).sort_values("LR", ascending=False).reset_index(drop=True)
    return {"tabla": tabla, "global_max": {"valor": float(obs.max()), "p": p_glob},
            "multivariado": {"valor": mv[0], "ventana": mv[1], "p": float((1 + (Mn >= mv[0]).sum()) / (B + 1))},
            "ventanas": vent, "B": B, "N": N, "alpha": alpha,
            "texto": ("Scan de ventana móvil calibrado por MaxT sobre %d salidas × %d ventanas: p global = %.3g. "
                      "Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos solo si p < %.2f; "
                      "no es predicción." % (K, len(vent), p_glob, alpha))}


# ----------------------------------------------------------------------------------------------
# 3) SignalDiscoveryEngine
# ----------------------------------------------------------------------------------------------
class SignalDiscoveryEngine:
    """
    Pipeline de 6 etapas con registro permanente. `db` es la ruta SQLite de audit_db (si es None no se persiste).
    Hipótesis estructurales (cada una con su H0 explícita, estadístico y tamaño de efecto):
      frecuencia[k]  H0: P(salida k) = p0                       (z² bilateral)
      ventana[k]     H0: sin exceso local de k en ventanas w    (LR de scan; MaxT)
      par[i,j]       H0: P(i y j juntos) = esperado             (z²; solo subconjunto)
      sesion[s,k]    H0: P(k | sesión s) = p0                   (z²; solo si hay varias sesiones)
    """

    def __init__(self, sp, db=None, alpha=0.05, frac_descubrimiento=0.6, ventanas=VENTANAS, max_pares=None):
        self.sp = gs.spec(sp)
        self.db = db
        self.alpha = alpha
        self.frac = frac_descubrimiento
        self.ventanas = ventanas
        self.max_pares = max_pares

    # -- Etapa 1: generación de la familia de hipótesis
    def _familia(self, Y, S, ns):
        sp = self.sp
        K = Y.shape[1]
        nombres, tipo, idx = [], [], []
        for k in range(K):
            nombres.append(f"frecuencia[{k}]"); tipo.append("frecuencia"); idx.append((k,))
        for k in range(K):
            nombres.append(f"ventana[{k}]"); tipo.append("ventana"); idx.append((k,))
        if sp.tipo == "subset":
            for i in range(K):
                for j in range(i + 1, K):
                    nombres.append(f"par[{i},{j}]"); tipo.append("par"); idx.append((i, j))
        if ns > 1:
            for s in range(ns):
                for k in range(K):
                    nombres.append(f"sesion[{s},{k}]"); tipo.append("sesion"); idx.append((s, k))
        return nombres, np.array(tipo), idx

    def _estadisticos(self, Y, S, ns, tipo, idx):
        """Vector de estadísticos (mayor = más raro) y vector de signo (exceso +1 / déficit -1)."""
        sp = self.sp
        N, K = Y.shape
        p0 = sp.p0
        out = np.zeros(len(tipo))
        sig = np.ones(len(tipo))
        f = Y.sum(0)
        z = (f - N * p0) / math.sqrt(N * p0 * (1 - p0))
        sc, _ = scan_por_salida(Y, p0, tuple(w for w in self.ventanas if w < N))
        if sp.tipo == "subset":
            C = Y.T @ Y
            pp0 = sp.n * (sp.n - 1) / (sp.V * (sp.V - 1))
            Zp = (C - N * pp0) / math.sqrt(N * pp0 * (1 - pp0))
        cel = None
        if ns > 1:
            Ns = np.maximum(np.bincount(S, minlength=ns), 1)
            cel = (np.eye(ns)[S].T @ Y - Ns[:, None] * p0) / np.sqrt(Ns[:, None] * p0 * (1 - p0))
        for h, (t, ix) in enumerate(zip(tipo, idx)):
            if t == "frecuencia":
                out[h], sig[h] = z[ix[0]] ** 2, np.sign(z[ix[0]]) or 1
            elif t == "ventana":
                out[h] = sc[ix[0]]
            elif t == "par":
                v = Zp[ix[0], ix[1]]
                out[h], sig[h] = v * v, np.sign(v) or 1
            else:
                v = cel[ix[0], ix[1]]
                out[h], sig[h] = v * v, np.sign(v) or 1
        return out, sig

    def _p_analitico(self, stat, tipo):
        """p bilateral (chi2_1) para los estadísticos z²; NaN para las ventanas (solo MaxT)."""
        p = np.full(len(stat), np.nan)
        m = tipo != "ventana"
        p[m] = stats.chi2.sf(stat[m], 1)
        return p

    def _test_unilateral(self, Y, S, t, ix, signo):
        """p unilateral en la dirección descubierta, sobre una muestra independiente (holdout / prospectiva)."""
        sp = self.sp
        N = len(Y)
        if N == 0:
            return float("nan"), float("nan"), 0
        if t in ("frecuencia", "ventana"):
            c, p0, n = Y[:, ix[0]].sum(), sp.p0, N
        elif t == "par":
            c, p0, n = (Y[:, ix[0]] * Y[:, ix[1]]).sum(), sp.n * (sp.n - 1) / (sp.V * (sp.V - 1)), N
        else:
            m = S == ix[0]
            c, p0, n = Y[m, ix[1]].sum(), sp.p0, int(m.sum())
        if n == 0:
            return float("nan"), float("nan"), 0
        z = (c - n * p0) / math.sqrt(n * p0 * (1 - p0))
        z = z * signo
        return float(stats.norm.sf(z)), float(c / n), int(n)

    def _efecto(self, Y, S, t, ix):
        sp = self.sp
        N = len(Y)
        if t in ("frecuencia", "ventana"):
            c, p0, n = int(Y[:, ix[0]].sum()), sp.p0, N
        elif t == "par":
            c, p0, n = int((Y[:, ix[0]] * Y[:, ix[1]]).sum()), sp.n * (sp.n - 1) / (sp.V * (sp.V - 1)), N
        else:
            m = S == ix[0]
            c, p0, n = int(Y[m, ix[1]].sum()), sp.p0, int(m.sum())
        return efecto_frecuencia(c, n, p0), p0, n

    def correr(self, draws, B=200, seed=0, dispositivo="numpy", run_id="", registrar=True):
        """Ejecuta las 6 etapas sobre `draws`. Devuelve dict con 'tabla' (todas las hipótesis candidatas/top), resumen
        de la familia y el número de hipótesis examinadas (m)."""
        import pandas as pd
        sp = self.sp
        N = len(draws)
        n_desc = int(N * self.frac)
        if n_desc < 150 or N - n_desc < 50:
            raise ValueError(f"muy pocos sorteos ({N}) para separar descubrimiento y holdout")
        Y = gs.indicadores(draws, sp)
        S = gs.sesion_codes(draws, sp)
        ns = int(S.max()) + 1 if (np.bincount(S) > 0).sum() > 1 else 1
        Yd, Yh, Sd, Sh = Y[:n_desc], Y[n_desc:], S[:n_desc], S[n_desc:]
        nombres, tipo, idx = self._familia(Yd, Sd, ns)
        # Etapa 2: descubrimiento
        obs, sig = self._estadisticos(Yd, Sd, ns, tipo, idx)
        # Etapa 3: contraste nulo Monte Carlo exacto (mismo N de descubrimiento)
        lotes = nf.generar_lotes(sp, B, n_desc, seed=seed, dispositivo=dispositivo)
        Pn = np.empty((B, len(tipo)))
        Sn = Sd
        for b in range(B):
            Pn[b], _ = self._estadisticos(gs.indicadores(lotes[b], sp), Sn, ns, tipo, idx)
        mu_, sd_ = Pn.mean(0), Pn.std(0, ddof=1) + 1e-12
        zobs = (obs - mu_) / sd_                                   # solo descriptivo (tamaño relativo a la nula)
        # Etapa 4: multiplicidad (minP de Westfall-Young exacto; sin estudentizar con momentos estimados)
        # minP con pivote ANALÍTICO común (-log p chi2_1; ventanas: 2·LR ~ chi2_1 asintótico). Valida el FWER sin importar si el
        # pivote es exacto: la distribución del máximo se simula con réplicas del nulo exacto (sin estimar momentos por columna).
        # El minP por rangos empíricos no sirve aquí: con m≫B casi toda réplica es máximo en alguna columna (p_adj≈1 aun con z=170).
        esc = np.where(tipo == "ventana", 2.0, 1.0)
        s_obs = -stats.chi2.logsf(obs * esc, 1)
        s_rep = -stats.chi2.logsf(Pn * esc[None, :], 1)
        Mx = s_rep.max(1)
        p_maxT = (1.0 + (Mx[None, :] >= s_obs[:, None]).sum(1)) / (B + 1.0)
        p_raw_mc = (1.0 + (Pn >= obs[None, :]).sum(0)) / (B + 1.0)
        p_an = self._p_analitico(obs, tipo)
        q_bh, q_by = mu.bh_q(p_an), mu.by_q(p_an)
        m = len(nombres)
        # candidatas: FWER (MaxT) o, de forma exploratoria, BH sobre las hipótesis con p analítico
        fwer = p_maxT < self.alpha
        expl = (q_bh < self.alpha) & ~fwer
        cand = np.where(fwer | expl)[0]
        top = np.argsort(np.where(np.isnan(p_an), p_maxT, p_an))[:20]
        sel = sorted(set(cand.tolist()) | set(top.tolist()))
        # potencia/MDE de la familia
        a_adj = self.alpha / max(m, 1)
        mde = efecto_minimo_detectable(n_desc, sp.p0, a_adj)
        mid = n_desc // 2
        filas = []
        conc = draws["concurso"].to_numpy()
        for h in sel:
            t, ix = tipo[h], idx[h]
            ef, p0h, nh = self._efecto(Yd, Sd, t, ix)
            p_h, f_h, n_h = self._test_unilateral(Yh, Sh, t, ix, sig[h])
            # estabilidad temporal: signo del exceso en cada mitad del descubrimiento
            _, f1, _ = self._test_unilateral(Yd[:mid], Sd[:mid], t, ix, sig[h])
            _, f2, _ = self._test_unilateral(Yd[mid:], Sd[mid:], t, ix, sig[h])
            mism = (np.sign(f1 - p0h) == np.sign(f2 - p0h) == sig[h]) if np.isfinite(f1 + f2) else False
            pot = potencia_z(nh, p0h, min(max(ef["frec"], p0h + 1e-9), 1 - 1e-9), a_adj) if sig[h] > 0 else float("nan")
            if not (fwer[h] or expl[h]):
                estado, nivel = "DESCARTADA", "REJECTED"
            elif np.isfinite(p_h) and p_h < 0.05 and np.sign(f_h - p0h) == sig[h]:
                estado = "EXPLORATORIA_PENDIENTE"
                nivel = "OUT_OF_SAMPLE_VALIDATED" if fwer[h] else "MULTIPLICITY_ADJUSTED"
            else:
                estado, nivel = "INESTABLE", "STATISTICALLY_SIGNIFICANT" if fwer[h] else "EXPLORATORY"
            filas.append({"hipotesis": nombres[h], "tipo": t, "estadistico": float(obs[h]), "z_nulo": float(zobs[h]),
                          "p_analitico": float(p_an[h]), "p_maxT": float(p_maxT[h]), "q_BH": float(q_bh[h]),
                          "q_BY": float(q_by[h]), "direccion": "exceso" if sig[h] > 0 else "déficit",
                          "frec_obs": ef["frec"], "frec_nula": p0h, "exceso_relativo": ef["exceso_relativo"],
                          "odds_ratio": ef["odds_ratio"], "KL_nats": ef["KL_nats"], "IC95": ef["IC95"],
                          "potencia": pot, "p_holdout": p_h, "frec_holdout": f_h, "n_holdout": n_h,
                          "estable_mitades": bool(mism), "estado": estado, "nivel_evidencia": nivel})
        tabla = pd.DataFrame(filas).sort_values(["p_maxT", "p_analitico"]).reset_index(drop=True)
        resumen = {"m_examinadas": m, "n_desc": n_desc, "n_holdout": N - n_desc, "B": B,
                   "FWER_candidatas": int(fwer.sum()), "BH_exploratorias": int(expl.sum()),
                   "MDE_frecuencia": mde, "p0": sp.p0,
                   "conteo": {e: int((tabla["estado"] == e).sum()) for e in ESTADOS} if len(tabla) else {}}
        resumen["texto"] = (
            f"Se examinaron {m} hipótesis (frecuencias, ventanas, pares, sesión×número). {int(fwer.sum())} superan "
            f"MaxT (FWER {self.alpha}) y {int(expl.sum())} más solo BH. Con N={n_desc} el efecto mínimo detectable "
            f"(80% potencia, α/m) es una frecuencia de {mde:.4f} vs p0={sp.p0:.4f}. "
            "Ninguna hipótesis es CONFIRMADA_PROSPECTIVA hasta replicarse en sorteos posteriores al registro.")
        res = {"tabla": tabla, "resumen": resumen, "juego": sp.clave}
        if registrar and self.db:
            self._registrar(res, draws, n_desc, run_id, seed, conc)
        return res

    # -- Etapa 6: registro
    def _registrar(self, res, draws, n_desc, run_id, seed, conc):
        import audit_db
        ult = int(conc.max())
        per = f"{int(conc[0])}-{int(conc[n_desc - 1])}"
        audit_db.registrar_familia(run_id, self.sp.clave, res["resumen"]["m_examinadas"], res["resumen"], per, self.db)
        for _, r in res["tabla"].iterrows():
            audit_db.registrar_hipotesis(
                run_id=run_id, juego=self.sp.clave, descripcion=r["hipotesis"], tipo=r["tipo"],
                periodo=per, h0="la salida ocurre con la probabilidad del mecanismo nulo",
                h1=f"{r['direccion']} persistente", metodo="SignalDiscoveryEngine/MaxT+holdout",
                parametros={"alpha": self.alpha, "seed": seed, "B": res["resumen"]["B"]},
                estadistico=r["estadistico"], p_valor=r["p_analitico"], p_ajustado=r["p_maxT"],
                efecto={k: r[k] for k in ("exceso_relativo", "odds_ratio", "KL_nats")},
                ic95=list(r["IC95"]), estabilidad=bool(r["estable_mitades"]),
                holdout={"p": r["p_holdout"], "frec": r["frec_holdout"], "n": r["n_holdout"]},
                estado=r["estado"], nivel=r["nivel_evidencia"], concurso_registro=ult,
                direccion=r["direccion"], db=self.db)

    # -- Control negativo: tasa de falsos descubrimientos del propio motor
    def control_negativo(self, N, reps=10, B=100, seed=0):
        """Corre el motor sobre `reps` historiales generados bajo el nulo (sin registrar) y devuelve cuántas veces
        produjo al menos una hipótesis FWER y al menos una EXPLORATORIA_PENDIENTE."""
        hits_fwer = hits_expl = 0
        for r in range(reps):
            d = gs.simular_sorteos(self.sp, N, seed=10_000 + seed + r)
            res = self.correr(d, B=B, seed=seed + r, registrar=False)
            hits_fwer += int(res["resumen"]["FWER_candidatas"] > 0)
            hits_expl += int((res["tabla"]["estado"] == "EXPLORATORIA_PENDIENTE").any()) if len(res["tabla"]) else 0
        return {"reps": reps, "tasa_FWER": hits_fwer / reps, "tasa_exploratoria_pendiente": hits_expl / reps,
                "alpha": self.alpha}

    # -- Prospectiva real: solo sorteos posteriores al registro
    def evaluar_prospectivas(self, draws, n_min=100, alpha=0.05):
        """Reevalúa hipótesis EXPLORATORIA_PENDIENTE del juego con los sorteos posteriores a `concurso_registro`. Un único
        contraste unilateral prefijado por hipótesis, con Bonferroni sobre las pendientes. Devuelve lista de cambios."""
        import audit_db
        pend = audit_db.listar_hipotesis(self.db, self.sp.clave, "EXPLORATORIA_PENDIENTE")
        if len(pend) and "tipo" in pend.columns:                    # las de módulos 3.0 se reevalúan re-ejecutando el módulo
            pend = pend[pend["tipo"] != "modulo_3.0"]
        if not len(pend):
            return []
        Y = gs.indicadores(draws, self.sp)
        S = gs.sesion_codes(draws, self.sp)
        conc = draws["concurso"].to_numpy()
        cambios = []
        a = alpha / len(pend)
        for _, h in pend.iterrows():
            m = conc > int(h["concurso_registro"])
            n_new = int(m.sum())
            if n_new < n_min:
                continue
            t, ix = self._parsear(h["descripcion"])
            sg = 1.0 if h["direccion"] == "exceso" else -1.0
            p, f, n = self._test_unilateral(Y[m], S[m], t, ix, sg)
            ok = np.isfinite(p) and p < a
            estado = "CONFIRMADA_PROSPECTIVA" if ok else "INESTABLE"
            nivel = "PROSPECTIVELY_REPLICATED" if ok else "REJECTED"
            audit_db.actualizar_hipotesis(h["id"], estado, nivel, {"p": p, "frec": f, "n": n, "alpha_ajustado": a}, self.db)
            cambios.append({"id": int(h["id"]), "hipotesis": h["descripcion"], "estado": estado, "p_prospectivo": p, "n": n})
        return cambios

    @staticmethod
    def _parsear(desc):
        tipo, resto = desc.split("[")
        ix = tuple(int(x) for x in resto.rstrip("]").split(","))
        return tipo, ix


# ----------------------------------------------------------------------------------------------
# 4) Orquestador LOTTERY 3.0: responde las 5 preguntas científicas con todos los módulos
# ----------------------------------------------------------------------------------------------
CFG_SD_DEF = {"activar": True, "B": 300, "B_modulos": 300, "alpha": 0.05, "ventanas": [15, 30, 60, 100],
              "evt": True, "bayes": True, "ising": True, "tda": True, "wavelet": True, "geometria": True,
              "kernel_cpd": True, "gnn": False, "online": True, "conformal": True, "hipotesis": True,
              "ventaja_oos": True, "K_externo": 3, "estabilidad": True}

# Estadísticos PRIMARIOS pre-especificados (uno o dos por módulo): solo ellos forman la familia BH que decide el estado.
# El resto de estadísticos del módulo son DESCRIPTIVOS (se muestran con su p MC nominal y no cuentan como hallazgo).
PRIMARIAS = {("scan", "máximo global (Kulldorff MaxT)"), ("scan", "multivariado"), ("crt", "crt_ewma|frecuencia"),
             ("crt", "crt_gap|frecuencia"), ("evt", "xi_GPD_der"), ("evt", "xi_GPD_izq"), ("ising", "J_frobenius2"),
             ("geometria", "d_FR_global"), ("wavelet", "cwt_max_potencia"), ("wavelet", "ciclo_media_max"),
             ("tda", "H1_persistencia_total"), ("kernel_cpd", "ganancia máx. 1 corte (RBF)")}

PREGUNTAS = (
    "¿Los sorteos son estadísticamente compatibles con el mecanismo aleatorio físico declarado?",
    "¿Existe algún sesgo persistente en números, posiciones, máquinas, épocas o sesiones?",
    "¿Las anomalías detectadas sobreviven a correcciones por multiplicidad y calibración contra el nulo físico?",
    "¿Esas anomalías se reproducen prospectivamente en periodos futuros sin sobreajuste?",
    "¿Existe alguna ventaja medible fuera de muestra frente a una selección uniforme sin reemplazo?",
)


def _norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def _potencia_aprox(z, alpha_adj):
    """Potencia aproximada de detectar un efecto de |z| desviaciones nulas (normal, varianza del nulo) a nivel alpha_adj.
    Es una cota ORIENTATIVA de sensibilidad (no potencia post-hoc del hallazgo): responde '¿si el efecto real fuese de
    este tamaño, cuánta probabilidad había de verlo?'."""
    from scipy.stats import norm
    if not np.isfinite(z):
        return float("nan")
    zc = norm.ppf(1 - min(alpha_adj, 0.5) / 2)
    return float(norm.cdf(abs(z) - zc) + norm.cdf(-abs(z) - zc))


def _estab_mitades(modulo, prueba, draws, sp, B, seed):
    """Reejecuta el módulo en cada mitad cronológica; estable si el signo de z coincide y |z|>1 en ambas. None si no aplica."""
    import games_spec as gs
    N = len(draws)
    if N < 400 or modulo in ("kernel_cpd",):
        return None
    mit = (draws.iloc[:N // 2], draws.iloc[N // 2:])
    zs = []
    try:
        for h in mit:
            if modulo == "ising":
                import fisica_estadistica as fe
                t = fe.prueba_ising(h, sp, B=B, seed=seed)
                zs.append(float(t.loc[t["estadistico"] == prueba, "z"].iloc[0]))
            elif modulo == "geometria":
                import geometria_info as gi
                t = gi.prueba_geometrica(h, sp, B=B, seed=seed, ventana=min(200, len(h) // 4), paso=max(10, len(h) // 40))
                zs.append(float(t.loc[t["estadistico"] == prueba, "z"].iloc[0]))
            elif modulo == "wavelet":
                import espectral_wavelet as ew
                t = ew.correr_wavelet(h, sp, B=B, seed=seed)["tabla"]
                zs.append(float(t.loc[t["estadistico"] == prueba, "z"].iloc[0]))
            elif modulo == "tda":
                import tda_avanzado as ta
                t = ta.correr_tda_avanzado(h, sp, B=B, seed=seed)["tabla"]
                zs.append(float(t.loc[t["resumen"] == prueba, "z"].iloc[0]))
            elif modulo == "evt":
                import evt_avanzado as ev
                t = ev.correr_evt(h, sp, B=max(B, 20), seed=seed)
                zs.append(float(t.loc[t["medida"] == prueba, "z"].iloc[0]))
            else:
                return None
    except Exception:
        return None
    return bool(len(zs) == 2 and np.all(np.isfinite(zs)) and np.sign(zs[0]) == np.sign(zs[1]) and min(abs(z) for z in zs) > 1.0)


def correr_signal_discovery(draws, sp, cfg=None, db=None, run_id="", seed=0, progreso=None, dispositivo="numpy"):
    """
    Ejecuta (con aislamiento de errores por módulo) el motor de hipótesis (CRT + scan + registro) y los módulos 3.0
    (EVT, Bayes jerárquico, Ising, TDA, wavelets, Fisher-Rao, KernelCPD, monitor online, conformal, ventaja OOS).
    Devuelve dict con 'hallazgos' (tabla unificada con efecto, potencia, estabilidad, p ajustado BH y estado),
    'preguntas' (veredicto de las 5 preguntas) y los resultados crudos de cada módulo.
    """
    import pandas as pd
    import time
    import games_spec as gs
    import multiplicidad as mp
    c = dict(CFG_SD_DEF)
    c.update(cfg or {})
    sp = gs.spec(sp)
    alpha, Bm = float(c["alpha"]), int(c["B_modulos"])
    res = {"juego": sp.clave, "N": len(draws), "config": c, "errores": [], "tiempos": {}, "crudo": {}}
    filas = []

    def paso(nombre, f, frac=None):
        t0 = time.time()
        try:
            r = f()
        except Exception as e:                                        # un módulo roto nunca tumba el resto
            res["errores"].append({"modulo": nombre, "error": f"{type(e).__name__}: {e}"})
            r = None
        res["tiempos"][nombre] = round(time.time() - t0, 2)
        if progreso and frac is not None:
            progreso(frac, f"{sp.clave}: {nombre}")
        return r

    def anadir(modulo, df, col_prueba, col_obs="obs", col_z="z", col_p="p_mc"):
        if df is None or not len(df):
            return
        for _, r in df.iterrows():
            filas.append({"modulo": modulo, "prueba": str(r[col_prueba]), "obs": float(r[col_obs]),
                          "z": float(r[col_z]), "p_mc": float(r[col_p])})

    # -- motor de hipótesis (CRT + scan + registro)
    eng = None
    if c["hipotesis"]:
        eng = SignalDiscoveryEngine(sp, db=db, alpha=alpha, ventanas=tuple(c["ventanas"]))
        res["motor"] = paso("motor_hipotesis", lambda: eng.correr(draws, B=int(c["B"]), seed=seed, dispositivo=dispositivo,
                                                                   run_id=run_id, registrar=bool(db)), 0.2)
        res["scan"] = paso("scan_estadistico", lambda: correr_scan(draws, sp, B=int(c["B"]), seed=seed,
                                                                    ventanas=tuple(c["ventanas"]), dispositivo=dispositivo,
                                                                    alpha=alpha), 0.3)
        if res["scan"]:
            filas.append({"modulo": "scan", "prueba": "máximo global (Kulldorff MaxT)", "obs": res["scan"]["global_max"]["valor"],
                          "z": float("nan"), "p_mc": res["scan"]["global_max"]["p"]})
            filas.append({"modulo": "scan", "prueba": "multivariado", "obs": res["scan"]["multivariado"]["valor"],
                          "z": float("nan"), "p_mc": res["scan"]["multivariado"]["p"]})
        for nombre, fn in (("crt_ewma|frecuencia", crt_ewma_dado_frecuencia), ("crt_gap|frecuencia", crt_gap_dado_frecuencia)):
            r = paso(nombre, lambda fn=fn: fn(draws, sp, B=int(c["B"]), seed=seed))
            if r is not None:
                res["crudo"][nombre] = r
                p = r.get("p") if isinstance(r, dict) else None
                if p is not None:
                    filas.append({"modulo": "crt", "prueba": nombre, "obs": float(r.get("estadistico", np.nan)),
                                  "z": float(r.get("z", np.nan)), "p_mc": float(p)})
    if c["evt"]:
        import evt_avanzado as ev
        res["crudo"]["evt"] = paso("evt", lambda: ev.correr_evt(draws, sp, B=max(Bm, 40), seed=seed, dispositivo=dispositivo), 0.4)
        anadir("evt", res["crudo"]["evt"], "medida")
    if c["ising"]:
        import fisica_estadistica as fe
        res["crudo"]["ising"] = paso("ising", lambda: fe.prueba_ising(draws, sp, B=Bm, seed=seed, dispositivo=dispositivo), 0.5)
        anadir("ising", res["crudo"]["ising"], "estadistico", col_p="p_mc_2l")
    if c["geometria"]:
        import geometria_info as gi
        res["crudo"]["geometria"] = paso("geometria", lambda: gi.prueba_geometrica(draws, sp, B=Bm, seed=seed,
                                                                                   dispositivo=dispositivo), 0.55)
        anadir("geometria", res["crudo"]["geometria"], "estadistico")
    if c["wavelet"]:
        import espectral_wavelet as ew
        r = paso("wavelet", lambda: ew.correr_wavelet(draws, sp, B=Bm, seed=seed, dispositivo=dispositivo), 0.6)
        res["crudo"]["wavelet"] = r
        if r:
            anadir("wavelet", r["tabla"], "estadistico", col_p="p_mc_der")
    if c["tda"]:
        import tda_avanzado as ta
        r = paso("tda", lambda: ta.correr_tda_avanzado(draws, sp, B=Bm, seed=seed, dispositivo=dispositivo), 0.7)
        res["crudo"]["tda"] = r
        if r:
            anadir("tda", r["tabla"], "resumen", col_p="p_mc_2l")
    if c["kernel_cpd"]:
        import cambios_kernel as ck
        r = paso("kernel_cpd", lambda: ck.correr_kernel_cpd(draws, sp, B=Bm, seed=seed, dispositivo=dispositivo), 0.75)
        res["crudo"]["kernel_cpd"] = r
        if r:
            filas.append({"modulo": "kernel_cpd", "prueba": "ganancia máx. 1 corte (RBF)", "obs": r["ganancia_obs"],
                          "z": r["z"], "p_mc": r["p_mc"]})
    if c["bayes"]:
        import bayes_jerarquico as bj
        r = paso("bayes_jerarquico", lambda: bj.correr_bayes_jerarquico(draws, sp, T=400, seed=seed), 0.8)
        res["crudo"]["bayes"] = r
    # -- multiplicidad entre módulos (BH sobre todas las pruebas frecuentistas calibradas) + efecto/potencia/estabilidad
    tabla = pd.DataFrame(filas)
    if len(tabla):
        tabla["primaria"] = [(r["modulo"], r["prueba"]) in PRIMARIAS for _, r in tabla.iterrows()]
        pv = tabla["p_mc"].to_numpy(float)
        prim = tabla["primaria"].to_numpy() & np.isfinite(pv)
        m = int(prim.sum())
        q = np.full(len(pv), np.nan)
        if m:
            q[prim] = mp.bh_q(pv[prim])
        tabla["q_BH"] = q
        B_fila = np.where(tabla["modulo"].isin(["scan", "crt"]), int(c["B"]), Bm)
        tabla["p_min_posible"] = 1.0 / (B_fila + 1.0)
        tabla["potencia_aprox"] = [_potencia_aprox(z, alpha / max(m, 1)) for z in tabla["z"]]
        est = []
        for _, r in tabla.iterrows():
            if (c["estabilidad"] and r["primaria"] and np.isfinite(r["q_BH"]) and r["q_BH"] < alpha
                    and r["modulo"] in ("ising", "geometria", "wavelet", "tda", "evt")):
                est.append(_estab_mitades(r["modulo"], r["prueba"], draws, sp, max(20, Bm // 2), seed))
            else:
                est.append(None)
        tabla["estable_mitades"] = est
        estados = []
        for _, r in tabla.iterrows():
            if not r["primaria"]:
                estados.append("DESCRIPTIVA")
            elif not np.isfinite(r["q_BH"]) or r["q_BH"] >= alpha:
                estados.append("DESCARTADA")
            elif r["estable_mitades"] is False:
                estados.append("INESTABLE")
            else:
                estados.append("EXPLORATORIA_PENDIENTE")
        tabla["estado"] = estados
        tabla["efecto"] = [("z=%.2f" % z if np.isfinite(z) else "LR/estadístico=%.3g" % o) for z, o in zip(tabla["z"], tabla["obs"])]
        tabla["limitacion_resolucion"] = tabla["primaria"] & (tabla["p_min_posible"] > alpha / max(m, 1))
        if tabla["limitacion_resolucion"].any():
            res.setdefault("advertencias", []).append(
                f"Resolución Monte Carlo insuficiente: con B={Bm} el menor p posible ({1 / (Bm + 1):.4f}) no permite rechazar tras BH "
                f"sobre {m} estadísticos primarios (se necesita p ≤ {alpha / m:.4f}). Use B_modulos ≥ {int(np.ceil(m / alpha))}.")
    res["hallazgos"] = tabla
    # -- registro de hallazgos y experimentos de los módulos
    if db and len(tabla):
        def _reg():
            import audit_db
            audit_db.init_db(db)
            conc = int(draws["concurso"].max())
            for _, r in tabla.iterrows():
                if r["estado"] in ("EXPLORATORIA_PENDIENTE", "INESTABLE"):
                    audit_db.registrar_hipotesis(
                        run_id=run_id, juego=sp.clave, descripcion=f"{r['modulo']}: {r['prueba']}", tipo="modulo_3.0",
                        periodo=f"1-{conc}", h0="el historial es compatible con el mecanismo nulo físico",
                        h1="desviación del estadístico respecto al nulo", metodo=f"{r['modulo']}/MC+BH",
                        parametros={"B": Bm, "alpha": alpha}, estadistico=float(r["obs"]), p_valor=float(r["p_mc"]),
                        p_ajustado=float(r["q_BH"]), efecto={"z": float(r["z"])},
                        estabilidad=None if r["estable_mitades"] is None else bool(r["estable_mitades"]),
                        estado=r["estado"], nivel="MULTIPLICITY_ADJUSTED", concurso_registro=conc, db=db)
            for mod, g in tabla.groupby("modulo"):
                audit_db.registrar_experimento(f"SD3_{run_id}_{sp.clave}_{mod}", sp.clave, f"signal_discovery/{mod}",
                                               version_reglas="3.0", semilla=seed, config={"B": Bm, "alpha": alpha},
                                               metricas={"n_pruebas": int(len(g)), "min_p": float(g["p_mc"].min()),
                                                         "n_significativas_BH": int((g["q_BH"] < alpha).sum()),
                                                         "n_primarias": int(g["primaria"].sum())},
                                               ruta=db)
        paso("registro_sqlite", _reg)
    # -- monitor online + conformal
    if c["online"]:
        import online_conformal as oc
        def _mon():
            m = oc.MonitorOnline(sp, seed=seed)
            al = m.correr(draws)
            return {"alarmas": al, "n_alarmas": len(al), "motor": m.motor, "umbral_PH": m.lam}
        res["crudo"]["online"] = paso("monitor_online", _mon, 0.85)
    if c["conformal"]:
        import online_conformal as oc
        res["crudo"]["conformal"] = paso("conformal", lambda: oc.correr_conformal(draws, sp, alpha=0.1, seed=seed), 0.88)
    # -- prospectivas
    if eng is not None and db:
        res["prospectivas"] = paso("prospectivas", lambda: eng.evaluar_prospectivas(draws), 0.9)
    # -- ventaja fuera de muestra (marginal + conjunta sin reemplazo) con Honesty Gate
    if c["ventaja_oos"]:
        res["ventaja_oos"] = paso("ventaja_oos", lambda: _ventaja_oos(draws, sp, c, seed), 0.95)
    res["preguntas"] = _responder_preguntas(res, alpha)
    if db:
        try:                                              # registro maestro común CLI/UI
            import audit_db
            audit_db.registrar_paso(run_id or "sd-" + audit_db.nuevo_run_id(), sp.clave, "signal_discovery",
                                    "COMPLETA" if not res["errores"] else "ERROR", int(draws["concurso"].max()),
                                    f"{len(res['errores'])} módulos con error", ruta=db)
        except Exception:
            pass
    if progreso:
        progreso(1.0, f"{sp.clave}: signal discovery listo")
    return res


def _ventaja_oos(draws, sp, c, seed):
    import pandas as pd
    import games_spec as gs
    import modelos_conjunto as mc
    Y = gs.indicadores(draws, sp)
    p0 = np.full(Y.shape[1], sp.p0)
    nombres = ["Uniforme", "EWMA"]
    reg = False
    if c.get("gnn"):
        import gnn_temporal as gt
        gt.registrar(torch_tambien=False)
        nombres.append("GNN_SAGE")
        reg = True
    try:
        wf = mc.walk_forward_anidado(Y, p0, modelos=nombres, K_externo=int(c["K_externo"]), seed=seed)
    finally:
        if reg:
            gt.desregistrar()
    filas, m = [], len(nombres) - 1
    for j, nom in enumerate(wf["nombres"]):
        if nom == "Uniforme":
            continue
        ig = mc.ganancia_informacion(wf["d"][:, j], B=500, seed=seed)
        dj = mc.ganancia_conjunta(wf["P"][nom], wf["Y_test"], sp)
        igj = mc.ganancia_informacion(dj, B=500, seed=seed)
        a2 = 1 - (1 - 0.05 / max(m, 1))
        filas.append({"modelo": nom, "IG_marginal_bits": ig["IG_bits_por_sorteo"], "IC95_marg": ig["IC95_bits"],
                      "IG_conjunta_bits": igj["IG_bits_por_sorteo"], "IC95_conj": igj["IC95_bits"],
                      "ventaja_medible": bool(ig["IC95_bits"][0] > 0 and igj["IC95_bits"][0] > 0)})
    return pd.DataFrame(filas)


def _responder_preguntas(res, alpha):
    t = res.get("hallazgos")
    n_test = int(t["primaria"].sum()) if (t is not None and len(t)) else 0
    n_sig = int(t["estado"].isin(["EXPLORATORIA_PENDIENTE", "INESTABLE"]).sum()) if n_test else 0
    n_inest = int((t["estado"] == "INESTABLE").sum()) if n_test else 0
    mot = res.get("motor")
    cont = mot["resumen"]["conteo"] if mot and mot.get("resumen") else {}
    fwer = mot["resumen"]["FWER_candidatas"] if mot else 0
    expl = cont.get("EXPLORATORIA_PENDIENTE", 0)
    pr = res.get("prospectivas") or []
    confirmadas = sum(1 for x in pr if str(x.get("estado_nuevo", x.get("estado", ""))) == "CONFIRMADA_PROSPECTIVA") if pr else 0
    vent = res.get("ventaja_oos")
    ventaja = [r["modelo"] for _, r in vent.iterrows() if r["ventaja_medible"]] if vent is not None and len(vent) else []
    P = []
    # 1
    desv = n_sig + fwer
    P.append({"n": 1, "pregunta": PREGUNTAS[0],
              "estado": "COMPATIBLE" if desv == 0 else "DESVIACION_A_REVISAR",
              "veredicto": ("Sin evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos "
                            f"({n_test} estadísticos primarios de módulos + {mot['resumen']['m_examinadas'] if mot else 0} hipótesis del motor). "
                            "Ausencia de evidencia no demuestra ausencia de sesgo: ver potencia/efecto mínimo detectable."
                            if desv == 0 else
                            f"Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos en {desv} "
                            "hallazgo(s) tras calibrar contra el nulo; requiere replicación prospectiva.")})
    # 2
    P.append({"n": 2, "pregunta": PREGUNTAS[1], "estado": "SIN_SESGO_PERSISTENTE" if (fwer + expl) == 0 else "CANDIDATOS",
              "veredicto": (f"El motor examinó {mot['resumen']['m_examinadas']} hipótesis (números, ventanas, pares, sesión×número): "
                            f"{fwer} superan MaxT (FWER) y {expl} quedan exploratorias pendientes tras holdout."
                            if mot else "Motor de hipótesis no ejecutado.")})
    # 3
    P.append({"n": 3, "pregunta": PREGUNTAS[2], "estado": "NINGUNA_SOBREVIVE" if n_sig == 0 and fwer == 0 else "ALGUNAS_SOBREVIVEN",
              "veredicto": f"De {n_test} estadísticos primarios de módulos, {n_sig} sobreviven a BH calibrado (de las cuales {n_inest} inestables "
                           f"entre mitades). Motor: {fwer} sobreviven al MaxT exacto."})
    # 4
    P.append({"n": 4, "pregunta": PREGUNTAS[3],
              "estado": "SIN_HIPOTESIS_PENDIENTES" if (expl + (n_sig - n_inest)) == 0 else "PENDIENTE_DE_FUTURO",
              "veredicto": ("No hay hipótesis exploratorias que reproducir." if (expl + n_sig - n_inest) == 0 else
                            "Las hipótesis exploratorias quedaron registradas con el último concurso; solo se confirman con "
                            "sorteos POSTERIORES (CONFIRMADA_PROSPECTIVA)."
                            ) + (f" Confirmadas prospectivamente hasta ahora: {confirmadas}." if pr else "")})
    # 5
    P.append({"n": 5, "pregunta": PREGUNTAS[4], "estado": "SIN_VENTAJA" if not ventaja else "VENTAJA_A_VALIDAR",
              "veredicto": ("Ningún modelo supera a la selección uniforme sin reemplazo fuera de muestra (IC95 de ganancia marginal y "
                            "conjunta incluye 0)." if not ventaja and vent is not None else
                            f"Modelos con IC95 > 0 en ganancia marginal y conjunta: {', '.join(ventaja)} (validar con Honesty "
                            "Gate, SPA y replicación)." if ventaja else "Ventaja OOS no calculada.")})
    return P
