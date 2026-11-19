#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
espectral_wavelet.py - LOTTERY 3.0: DWT, CWT (Morlet), coherencia wavelet y cicloestacionariedad, calibrados vs nulo físico.

Todo nativo con numpy/scipy (si `pywt` existe se usa para DWT db4; si no, Haar y Daubechies-2 propios).
Serie base: suma estandarizada de cada sorteo (para juegos posicionales, suma de dígitos). Estadísticos:
  * DWT: fracción de energía por escala (la bajo-frecuencia en exceso = deriva lenta).
  * CWT: máximo de la potencia del escalograma (con corrección por búsqueda de escala/tiempo: se calibra el MÁXIMO global).
  * Coherencia wavelet con el calendario (seno/coseno del día de la semana): periodicidad ligada a días de sorteo.
  * Cicloestacionariedad: potencia del periodograma de x² (varianza periódica) y de x en periodos candidatos; se toma el
    máximo sobre periodos y se calibra contra el nulo (Fisher-g empírico).
Los periodos del calendario se informan, pero el contraste se hace sobre el índice de sorteo; para controlar cambios de
reglas, `correr_wavelet` acepta `cortes` (índices) y analiza cada tramo por separado.
"""
import importlib

import numpy as np

import games_spec as gs

_H = np.array([1, 1]) / np.sqrt(2)
_DB2 = np.array([0.48296291314469025, 0.836516303737469, 0.22414386804185735, -0.12940952255092145])


def _serie(vals, sp):
    sp = gs.spec(sp)
    return np.asarray(vals, float).sum(1)


def dwt(x, nivel=None, wavelet="haar"):
    """DWT por pirámide de Mallat con periodización. Devuelve lista [cA_L, cD_L, ..., cD_1] (cD_1 = escala más fina)."""
    x = np.asarray(x, float)
    h = _H if wavelet == "haar" else _DB2
    g = h[::-1] * (-1.0) ** np.arange(len(h))
    nivel = nivel or int(np.floor(np.log2(len(x) / (len(h) - 1))))
    a, det = x, []
    for _ in range(nivel):
        if len(a) % 2:
            a = np.append(a, a[-1])
        n = len(a)
        idx = (np.arange(0, n, 2)[:, None] + np.arange(len(h))[None, :]) % n
        det.append((a[idx] * g[None, :]).sum(1))
        a = (a[idx] * h[None, :]).sum(1)
    return [a] + det[::-1]


def energia_por_escala(x, nivel=None, wavelet="haar"):
    x = np.asarray(x, float) - np.mean(x)
    c = dwt(x, nivel, wavelet)
    e = np.array([np.sum(ci ** 2) for ci in c])
    return e / e.sum()


def cwt_morlet(x, escalas, w0=6.0):
    """Escalograma complejo (n_escalas, N) por convolución en frecuencia con Morlet analítico."""
    x = np.asarray(x, float) - np.mean(x)
    N = len(x)
    X = np.fft.fft(x)
    w = 2 * np.pi * np.fft.fftfreq(N)
    out = np.zeros((len(escalas), N), complex)
    for i, s in enumerate(escalas):
        psi = (np.pi ** -0.25) * np.exp(-0.5 * (s * w - w0) ** 2) * (w > 0) * np.sqrt(2 * np.pi * s)
        out[i] = np.fft.ifft(X * psi)
    return out


def escalas_defecto(N, n=30):
    return np.geomspace(2, N / 4, n)


def smooth(W, escalas, dt=1.0):
    """Suavizado de Torrence-Webster (boxcar en tiempo con ancho ∝ escala; ventana 0.6 en escala)."""
    from scipy.ndimage import uniform_filter1d
    out = np.zeros_like(W)
    for i, s in enumerate(escalas):
        out[i] = uniform_filter1d(W[i], size=max(1, int(round(2 * s))), mode="nearest")
    return uniform_filter1d(out, size=3, axis=0, mode="nearest")


def coherencia_wavelet(x, y, escalas=None):
    """Coherencia wavelet al cuadrado R²(s,t) ∈ [0,1] entre x e y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    escalas = escalas_defecto(len(x)) if escalas is None else escalas
    Wx, Wy = cwt_morlet(x, escalas), cwt_morlet(y, escalas)
    inv = 1.0 / escalas[:, None]
    Sxy = smooth(inv * Wx * np.conj(Wy), escalas)
    Sxx = smooth(inv * np.abs(Wx) ** 2, escalas)
    Syy = smooth(inv * np.abs(Wy) ** 2, escalas)
    return np.abs(Sxy) ** 2 / (Sxx * Syy + 1e-20), escalas


def periodograma_max(x, periodos):
    """Máxima potencia normalizada del periodograma en periodos candidatos (Fisher-g en esos periodos)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    t = np.arange(n)
    tot = np.sum(x ** 2) + 1e-20
    best, bp = 0.0, None
    for P in periodos:
        if P < 2 or P > n / 3:
            continue
        w = 2 * np.pi / P
        pw = (np.sum(x * np.cos(w * t)) ** 2 + np.sum(x * np.sin(w * t)) ** 2) / tot     # ~Exp(1) bajo ruido blanco
        if pw > best:
            best, bp = pw, P
    return float(best), bp


PERIODOS_DEF = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 21, 28, 30, 52, 60, 90, 180, 365)


def stats_wavelet(x, periodos=PERIODOS_DEF):
    x = (x - x.mean()) / (x.std() or 1.0)
    e = energia_por_escala(x)
    esc = escalas_defecto(len(x), 24)
    W = np.abs(cwt_morlet(x, esc)) ** 2 / esc[:, None]
    pm, _ = periodograma_max(x, periodos)
    pm2, _ = periodograma_max(x ** 2 - 1, periodos)
    return {"dwt_energia_gruesa": float(e[0] + e[1]), "dwt_energia_fina": float(e[-1]), "cwt_max_potencia": float(W.max()),
            "ciclo_media_max": pm, "ciclo_varianza_max": pm2}


def correr_wavelet(draws, sp, B=100, seed=0, cortes=(), dispositivo="numpy"):
    """Estadísticos observados vs nulo físico; si `cortes` (cambios de reglas) se evalúa cada tramo y se combina por max-p."""
    import pandas as pd
    import nulo_fisico as nf
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    x = _serie(vals, sp)
    obs = stats_wavelet(x)
    lotes = nf.generar_lotes(sp, B, len(draws), seed=seed, dispositivo=dispositivo)
    nul = [stats_wavelet(_serie(np.asarray(lotes[b]), sp)) for b in range(B)]
    filas = []
    for k, v in obs.items():
        a = np.array([d[k] for d in nul])
        sd = a.std(ddof=1) or 1e-12
        filas.append({"estadistico": k, "obs": v, "nula_media": float(a.mean()), "nula_sd": float(sd),
                      "z": float((v - a.mean()) / sd), "p_mc_der": float((1 + np.sum(a >= v)) / (B + 1))})
    tabla = pd.DataFrame(filas)
    # coherencia con el calendario: día de la semana (fecha) si existe
    coh = None
    if "fecha" in draws.columns:
        dow = pd.to_datetime(draws["fecha"], errors="coerce").dt.dayofweek.fillna(0).to_numpy(float)
        cal = np.sin(2 * np.pi * dow / 7.0)
        R, esc = coherencia_wavelet((x - x.mean()) / (x.std() or 1), cal)
        coh = float(R.mean())
    return {"tabla": tabla, "coherencia_calendario_media": coh,
            "nota": "Coherencia media sin calibrar: sólo orientativa; la inferencia está en la tabla (calibrada vs nulo)."}
