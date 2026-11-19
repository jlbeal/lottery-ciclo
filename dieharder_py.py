#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dieharder_py.py - Equivalentes ESCALADOS de las 15 pruebas Dieharder, nativos en Python (sin ejecutar el binario).

Pruebas: Birthday Spacings, Overlapping Permutations, Rank 32x32, Rank 6x8, Bitstream, OPSO, OQSO, DNA,
Count-the-1s (stream), Count-the-1s (specific byte), Parking Lot, Minimum Distance (2D), Squeeze, Runs, Craps.

LIMITACIÓN QUE HAY QUE LEER: las pruebas Dieharder originales consumen de 10^5 a 10^9 números uniformes; el historial de
un juego tiene unos miles de sorteos (decenas de miles de bits). Estas versiones son ANÁLOGOS con tamaños reducidos
(palabras más cortas, menos intentos) que miden la misma idea (huecos, permutaciones, rangos, empaquetado, etc.). Como
sus estadísticos reducidos NO tienen la distribución exacta de Dieharder, ningún p-valor analítico se usa: cada p se
obtiene contra el nulo simulado del propio juego (mismo N, misma codificación), con cola extrema por GPD cuando se
pide. Con N pequeño tienen potencia baja: sirven para descartar defectos GRANDES del generador, no sesgos finos.

DiehardScore por prueba (misma regla que Dieharder sobre el p bilateral p2 = 2*min(pI, pD)):
    PASSED = 0  si p2 >= 0.01 ;  WEAK = 1  si 1e-6 <= p2 < 0.01 ;  FAILED = 2  si p2 < 1e-6.
Con B simulaciones solo se resuelve p2 >= 2/(B+1); por debajo de eso se usa la GPD (nulo_fisico.p_extremo).
Fuente de números: el flujo de bits de nist_sp800_22.bits_desde_valores; uniformes = palabras de 16 bits / 2^16.
"""
import math

import numpy as np
import pandas as pd

import games_spec as gs
import nist_sp800_22 as ns
import nulo_fisico as nf

W = 16


def uniformes(e, w=W):
    n = len(e) // w
    x = e[:n * w].reshape(n, w).astype(np.int64)
    return (x * (2 ** np.arange(w - 1, -1, -1))).sum(1) / float(2 ** w)


def _letras(e, b):
    n = len(e) // b
    return (e[:n * b].reshape(n, b).astype(np.int64) * (2 ** np.arange(b - 1, -1, -1))).sum(1)


def _palabras(letras, k, base):
    n = len(letras) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    w = np.zeros(n, dtype=np.int64)
    for j in range(k):
        w = w * base + letras[j:j + n]
    return w


# ---- pruebas: cada una devuelve un escalar (nan si el flujo no alcanza) -------------------------------------
def birthday_spacings(e, m=32, d=13):
    U = uniformes(e)
    T = len(U) // m
    if T < 5:
        return float("nan")
    dias = np.floor(U[:T * m].reshape(T, m) * 2 ** d).astype(np.int64)
    tot = 0
    for t in range(T):
        s = np.sort(dias[t])
        sp = np.sort(np.diff(s))
        tot += int((np.diff(sp) == 0).sum())
    return float(tot)                                   # nula: ~Poisson(T * m^3 / (4 * 2^d))


def overlapping_permutations(e):
    U = uniformes(e)
    for m in (5, 4, 3):
        T = len(U) // m
        if T >= 5 * math.factorial(m):
            X = U[:T * m].reshape(T, m)
            code = np.zeros(T, dtype=np.int64)
            for i in range(m):                              # rango lexicográfico por conteo de menores
                code = code * (m - i) + (X[:, i + 1:] < X[:, [i]]).sum(1)
            c = np.bincount(code, minlength=math.factorial(m)).astype(float)
            E = T / math.factorial(m)
            return float(((c - E) ** 2 / E).sum())
    return float("nan")


def _p_rango(m, n):
    """P(rango = r) de una matriz m x n binaria uniforme sobre GF(2), r = 0..min(m, n) (enteros exactos)."""
    p = []
    for r in range(0, min(m, n) + 1):
        num, den = 1, 2 ** (m * n)
        for i in range(r):
            num *= (2 ** m - 2 ** i) * (2 ** n - 2 ** i)
            den *= (2 ** r - 2 ** i)
        p.append(num / den)
    return np.array(p)


def _rank_chi2(e, filas, cols, tope):
    """chi2 del rango sobre GF(2) de matrices filas x cols; clases: rango = max, max-1, ..., <= tope."""
    N = len(e) // (filas * cols)
    if N < 20:
        return float("nan")
    packed = e[:N * filas * cols].reshape(N, filas, cols).astype(np.int64)
    pot = 2 ** np.arange(cols - 1, -1, -1)
    ranks = np.array([ns._rank_gf2([int(v) for v in (packed[i] * pot).sum(1)], cols) for i in range(N)])
    p = _p_rango(filas, cols)
    rmax = min(filas, cols)
    pr = np.array([p[r] for r in range(rmax, tope, -1)] + [p[:tope + 1].sum()])
    F = np.array([(ranks == r).sum() for r in range(rmax, tope, -1)] + [(ranks <= tope).sum()], float)
    E = N * pr
    ok = E >= 1e-12
    return float(((F[ok] - E[ok]) ** 2 / E[ok]).sum())


def rank_32x32(e):
    return _rank_chi2(e, 32, 32, 30)


def rank_6x8(e):
    return _rank_chi2(e, 6, 8, 4)


def _b_para(n, k, bmax):
    """Mayor b (bits por letra) tal que haya al menos media palabra por celda: n/b >= 2^(b*k)/2 (la nula de celdas
    vacías no queda degenerada ni todo ocupado)."""
    for b in range(bmax, 0, -1):
        if n // b >= 2 ** (b * k) / 2:
            return b
    return 0


def _celdas_vacias(e, b, k):
    L = _letras(e, b)
    w = _palabras(L, k, 2 ** b)
    cel = 2 ** (b * k)
    if len(w) < cel / 4:
        return float("nan")
    return float(cel - len(np.unique(w)))


def bitstream(e):
    n = len(e)
    w = int(max(6, min(16, math.floor(math.log2(max(n, 64))) - 1)))
    pal = _palabras(e.astype(np.int64), w, 2)
    return float(2 ** w - len(np.unique(pal)))


def opso(e):
    b = _b_para(len(e), 2, 8)
    return _celdas_vacias(e, b, 2) if b else float("nan")


def oqso(e):
    b = _b_para(len(e), 4, 4)
    return _celdas_vacias(e, b, 4) if b else float("nan")


def dna(e):
    for k in (8, 7, 6, 5, 4, 3):
        if len(e) // 2 >= 4 ** k / 2:
            return _celdas_vacias(e, 2, k)
    return float("nan")


_P_1S = np.array([37, 56, 70, 56, 37]) / 256.0


def _letras_1s(bytes_):
    pop = np.array([bin(i).count("1") for i in range(256)])
    c = pop[bytes_]
    return np.clip(c, 2, 6) - 2                                    # 5 letras: <=2, 3, 4, 5, >=6


def _q_diff(L, k=3):
    if len(L) < 5 * 5 ** k:
        k = 2
    wk = _palabras(L, k, 5)
    wk1 = _palabras(L, k - 1, 5)
    if len(wk) < 5 * 5 ** k:
        return float("nan")

    def Q(w, kk):
        pr = np.ones(1)
        for _ in range(kk):
            pr = np.outer(pr, _P_1S).ravel()
        c = np.bincount(w, minlength=5 ** kk).astype(float)
        E = len(w) * pr
        return float(((c - E) ** 2 / E).sum())
    return Q(wk, k) - Q(wk1, k - 1)


def count_1s_stream(e):
    nb = len(e) // 8
    by = (e[:nb * 8].reshape(nb, 8).astype(np.int64) * (2 ** np.arange(7, -1, -1))).sum(1)
    return _q_diff(_letras_1s(by), 3)


def count_1s_specific(e):
    U = uniformes(e)
    by = np.floor(U * 65536).astype(np.int64) & 0xFF                # byte bajo de cada palabra
    return _q_diff(_letras_1s(by), 3)


def parking_lot(e, L=100.0, max_int=2500):
    U = uniformes(e)
    k = min(len(U) // 2, max_int)
    if k < 200:
        return float("nan")
    xs, ys = U[:2 * k:2] * L, U[1:2 * k:2] * L
    celda = {}
    parked = 0
    for x, y in zip(xs, ys):
        cx, cy = int(x), int(y)
        ok = True
        for ax in (cx - 1, cx, cx + 1):
            for ay in (cy - 1, cy, cy + 1):
                for (px, py) in celda.get((ax, ay), ()):
                    if abs(px - x) < 1 and abs(py - y) < 1:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            celda.setdefault((cx, cy), []).append((x, y))
            parked += 1
    return float(parked)


def minimum_distance(e, n_pts=200):
    U = uniformes(e)
    n_pts = int(max(20, min(n_pts, len(U) // 8)))
    T = len(U) // (2 * n_pts)
    if T < 3:
        return float("nan")
    acc = []
    for t in range(T):
        P = U[t * 2 * n_pts:(t + 1) * 2 * n_pts].reshape(n_pts, 2)
        D = ((P[:, None, :] - P[None, :, :]) ** 2).sum(2)
        D[np.diag_indices(n_pts)] = np.inf
        d2 = D.min()
        acc.append(1 - math.exp(-d2 * n_pts * (n_pts - 1) * math.pi / 2))   # ~U(0,1) bajo nula (aprox.)
    return float(np.mean(acc))


def squeeze(e, trials=400, k0=2 ** 16):
    U = uniformes(e)
    i, iters = 0, []
    while len(iters) < trials and i < len(U) - 1:
        k, j = k0, 0
        while k > 1 and i < len(U):
            k = math.ceil(k * max(U[i], 1e-12))
            i += 1
            j += 1
        if k <= 1:
            iters.append(j)
    if len(iters) < 15:
        return float("nan")
    return float(np.mean(iters))


def runs_ud(e):
    U = uniformes(e)
    N = len(U)
    if N < 50:
        return float("nan")
    s = np.sign(np.diff(U))
    r = 1 + int((s[1:] != s[:-1]).sum())
    return float((r - (2 * N - 1) / 3) / math.sqrt((16 * N - 29) / 90))


def craps(e):
    U = uniformes(e)
    d = (np.floor(U * 6).astype(int) + 1)
    i, wins, games = 0, 0, 0
    while i + 1 < len(d):
        s = d[i] + d[i + 1]
        i += 2
        if s in (7, 11):
            wins += 1
        elif s not in (2, 3, 12):
            punto, ok = s, None
            while i + 1 < len(d):
                t = d[i] + d[i + 1]
                i += 2
                if t == punto:
                    ok = True
                    break
                if t == 7:
                    ok = False
                    break
            if ok is None:
                break
            wins += int(ok)
        games += 1
    if games < 50:
        return float("nan")
    p = 244 / 495
    return float((wins - games * p) / math.sqrt(games * p * (1 - p)))


PRUEBAS = {"birthday_spacings": birthday_spacings, "overlapping_permutations": overlapping_permutations,
           "rank_32x32": rank_32x32, "rank_6x8": rank_6x8, "bitstream": bitstream, "opso": opso, "oqso": oqso,
           "dna": dna, "count_1s_stream": count_1s_stream, "count_1s_specific": count_1s_specific,
           "parking_lot": parking_lot, "minimum_distance": minimum_distance, "squeeze": squeeze, "runs": runs_ud,
           "craps": craps}


def correr_suite(e):
    out = {}
    for k, f in PRUEBAS.items():
        try:
            out[k] = float(f(np.asarray(e, dtype=np.int8)))
        except Exception:
            out[k] = float("nan")
    return out


def diehard_score(p2):
    if not np.isfinite(p2):
        return None
    return 0 if p2 >= 0.01 else (1 if p2 >= 1e-6 else 2)


def correr_dieharder(draws, sp, modo="paridad", B=200, seed=0, dispositivo="numpy", usar_gpd=True):
    """DataFrame: prueba, estadistico, p_izq, p_der, p2, DiehardScore (0/1/2), n_bits, nota. B>=19 obligatorio."""
    sp = gs.spec(sp)
    if B < 19:
        raise ValueError("Dieharder escalado exige B >= 19 simulaciones para calibrar contra el nulo físico")
    vals = gs.valores(draws, sp)
    e = ns.bits_desde_valores(vals, sp, modo)
    obs = correr_suite(e)
    lotes = nf.generar_lotes(sp, int(B), len(vals), seed=seed, dispositivo=dispositivo)
    sim = {k: [] for k in PRUEBAS}
    for b in range(int(B)):
        r = correr_suite(ns.bits_desde_valores(lotes[b], sp, modo))
        for k in PRUEBAS:
            sim[k].append(r[k])
    filas = []
    for k in PRUEBAS:
        z = np.array(sim[k], float)
        z = z[np.isfinite(z)]
        if len(z) < 19 or not np.isfinite(obs[k]):
            filas.append({"prueba": k, "estadistico": obs[k], "p_izq": np.nan, "p_der": np.nan, "p2": np.nan,
                          "DiehardScore": None, "n_bits": len(e), "nota": "no aplica: flujo corto o nula degenerada"})
            continue
        if usar_gpd:
            qu = 0.8 if len(z) < 500 else 0.9
            pi_ = nf.p_extremo(z, obs[k], "izquierda", q_umbral=qu, B_gof=100, seed=seed)["p"]
            pd_ = nf.p_extremo(z, obs[k], "derecha", q_umbral=qu, B_gof=100, seed=seed)["p"]
        else:
            pi_ = (1 + (z <= obs[k]).sum()) / (len(z) + 1)
            pd_ = (1 + (z >= obs[k]).sum()) / (len(z) + 1)
        p2 = float(min(1.0, 2 * min(pi_, pd_)))
        filas.append({"prueba": k, "estadistico": obs[k], "p_izq": float(pi_), "p_der": float(pd_), "p2": p2,
                      "DiehardScore": diehard_score(p2), "n_bits": len(e), "nota": f"nula MC B={len(z)}"})
    df = pd.DataFrame(filas)
    df.attrs.update({"juego": sp.clave, "modo": modo})
    return df
