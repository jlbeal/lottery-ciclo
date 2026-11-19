#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nist_sp800_22.py - Batería NIST SP 800-22 sobre el flujo binario de los sorteos (13 pruebas + variante de excursiones).

Pruebas: Frequency (monobit), Block Frequency (M=128/256/512), Runs, Longest Run of Ones, Binary Matrix Rank (32x32),
DFT Spectral, Non-overlapping Template, Overlapping Template, Maurer Universal (L=6), Approximate Entropy, Serial,
Cumulative Sums (adelante/atrás), Random Excursions (+ Variant). Las fórmulas son las del documento NIST (p analítico).

CODIFICACIÓN (declarada, "libre de artefactos" en la medida de lo posible):
  * modo 'paridad': por cada valor extraído, el bit bajo de (x - vmin). En subset se lee en orden creciente (los datos
    no conservan el orden de extracción) y en posicional en el orden de las posiciones. Con V par el bit es exactamente
    equiprobable; con V impar (Melate-Retro V=39, Gana-Gato V=5) hay un sesgo de 1/(2V) en el bit marginal y en subset
    los bits ordenados no son independientes: por eso NO se confía en el p analítico sino en el calibrado:
  * CALIBRACIÓN: el p que se reporta (`p_mc`) se calcula contra el MISMO estadístico (el p analítico) obtenido en B
    conjuntos simulados con el nulo físico exacto del juego y el mismo N, codificados igual. Así cualquier artefacto de
    la codificación (V impar, orden creciente) también está en la nula y se cancela. Si B no se da, solo se
    devuelve el p analítico, marcado como no calibrado. `p_final` = p calibrado contra el nulo físico (3.0); `p_conservador` = max(p analítico, p calibrado por
    GPD/empírico sobre -ln p): conservador, porque las colas analíticas de NIST son poco fiables con flujos cortos.
  * Con flujos cortos (p.ej. 25 mil bits en Melate) varias pruebas están por debajo del tamaño recomendado por NIST
    (matriz de rango >= 38 matrices, excursiones J >= 500, plantillas, etc.): se calculan igual, pero solo se
    interpretan vía `p_mc`; las que no alcanzan un mínimo duro devuelven NaN con la razón.
"""
import math

import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.special import erfc

import games_spec as gs
import nulo_fisico as nf

_igamc = special.gammaincc


# ----------------------------------------------------------------------------------------------
# Codificación
# ----------------------------------------------------------------------------------------------
def bits_desde_valores(vals, sp, modo="paridad"):
    """vals: (N, n) enteros -> flujo 0/1 (int8). Ver nota de codificación en el docstring del módulo."""
    sp = gs.spec(sp)
    v = np.asarray(vals).astype(int) - sp.vmin
    if modo == "paridad":
        if sp.tipo == "posicional" and sp.V % 2 == 1:           # se descarta el último valor para equilibrar el bit
            v = v[v < sp.V - 1]
            return (v % 2).astype(np.int8)
        return (v.reshape(-1) % 2).astype(np.int8)
    if modo == "suma":                                           # 1 bit por sorteo: suma por encima de la mediana nula
        s = v.sum(1)
        med = np.median(nf.generar_lotes(sp, 1, 20000, seed=1, dispositivo="numpy")[0].astype(int).sum(1)
                        - sp.n * sp.vmin)
        s = s[s != med]
        return (s > med).astype(np.int8)
    raise ValueError(f"modo de codificación desconocido: {modo}")


# ----------------------------------------------------------------------------------------------
# Pruebas (cada una devuelve p analítico, nan si no aplica)
# ----------------------------------------------------------------------------------------------
def frequency(e):
    n = len(e)
    s = abs(int((2 * e.astype(int) - 1).sum())) / math.sqrt(n)
    return float(erfc(s / math.sqrt(2)))


def block_frequency(e, M):
    n = len(e)
    N = n // M
    if N < 2 or M < 20:
        return float("nan")
    pi = e[:N * M].reshape(N, M).mean(1)
    return float(_igamc(N / 2, 4 * M * ((pi - 0.5) ** 2).sum() / 2))


def runs(e):
    n = len(e)
    pi = e.mean()
    if pi in (0.0, 1.0):
        return float("nan")
    v = 1 + int((e[1:] != e[:-1]).sum())
    return float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi))))


_LR = {8: (3, [0.2148, 0.3672, 0.2305, 0.1875], (1, 4)),
       128: (5, [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124], (4, 9)),
       10000: (6, [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727], (10, 16))}


def longest_run(e):
    n = len(e)
    M = 8 if n < 6272 else (128 if n < 750000 else 10000)
    if n < 128:
        return float("nan")
    K, pi, (lo, hi) = _LR[M]
    N = n // M
    B = e[:N * M].reshape(N, M)
    c = np.zeros(N, int)
    mx = np.zeros(N, int)
    for j in range(M):
        c = (c + 1) * B[:, j]
        mx = np.maximum(mx, c)
    cls = np.clip(mx, lo, hi) - lo                   # clases: <=lo, lo+1, ..., >=hi
    v = np.bincount(cls, minlength=K + 1)[:K + 1]
    exp = N * np.array(pi)
    return float(_igamc(K / 2, ((v - exp) ** 2 / exp).sum() / 2))


def _rank_gf2(rows, ncols=32):
    rows = list(rows)
    r = 0
    for col in range(ncols - 1, -1, -1):
        piv = next((i for i in range(r, len(rows)) if (rows[i] >> col) & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and (rows[i] >> col) & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def binary_rank(e):
    N = len(e) // 1024
    if N < 10:
        return float("nan")
    packed = np.packbits(e[:N * 1024].reshape(N, 1024).astype(np.uint8), axis=1).reshape(N, 32, 4)
    ranks = np.empty(N, int)
    for i in range(N):
        ranks[i] = _rank_gf2([int.from_bytes(packed[i, r].tobytes(), "big") for r in range(32)])
    F = np.array([(ranks == 32).sum(), (ranks == 31).sum(), (ranks <= 30).sum()], float)
    pi = np.array([0.2888, 0.5776, 0.1336])
    return float(math.exp(-(((F - N * pi) ** 2) / (N * pi)).sum() / 2))


def dft_spectral(e):
    n = len(e) - (len(e) % 2)
    if n < 100:
        return float("nan")
    x = 2.0 * e[:n] - 1
    mag = np.abs(np.fft.rfft(x))[:n // 2]
    T = math.sqrt(math.log(1 / 0.05) * n)
    N0 = 0.95 * n / 2
    N1 = float((mag < T).sum())
    return float(erfc(abs((N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4)) / math.sqrt(2)))


def _plantillas_aperiodicas(m):
    out = []
    for t in range(1, 2 ** m - 1):
        s = format(t, f"0{m}b")
        if all(s[:m - k] != s[k:] for k in range(1, m)):
            out.append(t)
    return out


def _ventanas(e, m):
    n = len(e)
    w = np.zeros(n - m + 1, dtype=np.int64)
    for j in range(m):
        w = (w << 1) | e[j:n - m + 1 + j].astype(np.int64)
    return w


def non_overlapping_template(e, m=9, n_plantillas=4, N=8):
    n = len(e)
    M = n // N
    if M < 4 * m:
        return [float("nan")] * n_plantillas
    allt = _plantillas_aperiodicas(m)
    pasos = max(1, len(allt) // n_plantillas)
    plant = allt[::pasos][:n_plantillas]
    w = _ventanas(e[:N * M], m)
    mu = (M - m + 1) / 2 ** m
    sg2 = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    ps = []
    for t in plant:
        hit = (w == t)
        W = np.array([hit[b * M:b * M + M - m + 1].sum() for b in range(N)], float)   # aperiódica: sin solapes
        ps.append(float(_igamc(N / 2, ((W - mu) ** 2 / sg2).sum() / 2)))
    return ps


_OT_PI = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865])


def overlapping_template(e, m=9, M=1032):
    N = len(e) // M
    if N < 8:
        return float("nan")
    w = _ventanas(e[:N * M], m)
    hit = (w == 2 ** m - 1)
    v = np.zeros(6)
    for b in range(N):
        c = int(hit[b * M:b * M + M - m + 1].sum())
        v[min(c, 5)] += 1
    exp = N * _OT_PI
    return float(_igamc(5 / 2, ((v - exp) ** 2 / exp).sum() / 2))


_MAU_E = {6: 5.2177052, 7: 6.1962507, 8: 7.1836656, 9: 8.1764248, 10: 9.1723243}
_MAU_V = {6: 2.954, 7: 3.125, 8: 3.238, 9: 3.311, 10: 3.356}


def maurer_universal(e, L=6):
    Q = 10 * 2 ** L
    nb = len(e) // L
    K = nb - Q
    if K < 100:
        return float("nan")
    blocks = (e[:nb * L].reshape(nb, L).astype(np.int64) * (2 ** np.arange(L - 1, -1, -1))).sum(1)
    last = np.zeros(2 ** L, dtype=np.int64)
    for i in range(Q):
        last[blocks[i]] = i + 1
    tot = 0.0
    for i in range(Q, nb):
        v = blocks[i]
        tot += math.log2(i + 1 - last[v])
        last[v] = i + 1
    fn = tot / K
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sig = c * math.sqrt(_MAU_V[L] / K)
    return float(erfc(abs(fn - _MAU_E[L]) / (math.sqrt(2) * sig)))


def _conteo_circular(e, m):
    n = len(e)
    ext = np.concatenate([e, e[:m - 1]]) if m > 1 else e
    w = _ventanas(ext, m) if m > 1 else e.astype(np.int64)
    return np.bincount(w, minlength=2 ** m).astype(float)


def approximate_entropy(e, m):
    n = len(e)
    if n < 2 ** (m + 5):
        return float("nan")

    def phi(mm):
        c = _conteo_circular(e, mm) / n
        c = c[c > 0]
        return float((c * np.log(c)).sum())
    apen = phi(m) - phi(m + 1)
    return float(_igamc(2 ** (m - 1), 2 * n * (math.log(2) - apen) / 2))


def serial(e, m):
    n = len(e)
    if n < 2 ** (m + 2) or m < 3:
        return [float("nan"), float("nan")]

    def psi(mm):
        if mm <= 0:
            return 0.0
        c = _conteo_circular(e, mm)
        return float(2 ** mm / n * (c ** 2).sum() - n)
    d1 = psi(m) - psi(m - 1)
    d2 = psi(m) - 2 * psi(m - 1) + psi(m - 2)
    return [float(_igamc(2 ** (m - 2), d1 / 2)), float(_igamc(2 ** (m - 3), d2 / 2))]


def cusum(e, atras=False):
    x = 2 * e.astype(int) - 1
    if atras:
        x = x[::-1]
    n = len(x)
    z = float(np.abs(np.cumsum(x)).max())
    if z == 0:
        return 1.0
    sn = math.sqrt(n)
    k1 = np.arange(int(np.trunc((-n / z + 1) / 4)), int(np.trunc((n / z - 1) / 4)) + 1)
    k2 = np.arange(int(np.trunc((-n / z - 3) / 4)), int(np.trunc((n / z - 1) / 4)) + 1)
    Phi = stats.norm.cdf
    s1 = (Phi((4 * k1 + 1) * z / sn) - Phi((4 * k1 - 1) * z / sn)).sum()
    s2 = (Phi((4 * k2 + 3) * z / sn) - Phi((4 * k2 + 1) * z / sn)).sum()
    return float(min(1.0, max(0.0, 1 - s1 + s2)))


def _simes(ps):
    ps = np.sort(np.array([p for p in ps if np.isfinite(p)], float))
    return float(np.min(ps * len(ps) / (np.arange(len(ps)) + 1))) if len(ps) else float("nan")


def _ciclos(e):
    S = np.concatenate([[0], np.cumsum(2 * e.astype(int) - 1), [0]])
    ciclo = np.cumsum(S == 0) - 1
    J = int((S[1:] == 0).sum())
    return S, ciclo, J


def random_excursions(e, J_min=30):
    S, ciclo, J = _ciclos(e)
    if J < J_min:
        return float("nan")
    ps = []
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        vis = np.bincount(ciclo[S == x], minlength=J + 1)[:J]
        nu = np.bincount(np.minimum(vis, 5), minlength=6)[:6].astype(float)
        a = abs(x)
        pk = [1 - 1 / (2 * a)] + [(1 / (4 * a * a)) * (1 - 1 / (2 * a)) ** (k - 1) for k in range(1, 5)] \
            + [(1 / (2 * a)) * (1 - 1 / (2 * a)) ** 4]
        exp = J * np.array(pk)
        ps.append(float(_igamc(5 / 2, ((nu - exp) ** 2 / exp).sum() / 2)))
    return _simes(ps)


def random_excursions_variant(e, J_min=30):
    S, ciclo, J = _ciclos(e)
    if J < J_min:
        return float("nan")
    ps = []
    for x in list(range(-9, 0)) + list(range(1, 10)):
        xi = int((S == x).sum())
        ps.append(float(erfc(abs(xi - J) / math.sqrt(2 * J * (4 * abs(x) - 2)))))
    return _simes(ps)


# ----------------------------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------------------------
def correr_suite(e, bloques=(128, 256, 512), n_plantillas=4, apen_m=(2, 3), serial_m=(3, 5)):
    """Todas las pruebas sobre el flujo e (0/1). Devuelve dict nombre -> p analítico (nan si no aplica)."""
    e = np.asarray(e, dtype=np.int8)
    out = {"frequency": frequency(e)}
    for M in bloques:
        out[f"block_frequency_M{M}"] = block_frequency(e, M)
    out["runs"] = runs(e)
    out["longest_run"] = longest_run(e)
    out["binary_matrix_rank"] = binary_rank(e)
    out["dft_spectral"] = dft_spectral(e)
    for i, p in enumerate(non_overlapping_template(e, 9, n_plantillas)):
        out[f"non_overlapping_template_{i + 1}"] = p
    out["overlapping_template"] = overlapping_template(e)
    out["maurer_universal"] = maurer_universal(e)
    for m in apen_m:
        out[f"approximate_entropy_m{m}"] = approximate_entropy(e, m)
    for m in serial_m:
        p1, p2 = serial(e, m)
        out[f"serial_m{m}_d1"], out[f"serial_m{m}_d2"] = p1, p2
    out["cusum_adelante"] = cusum(e)
    out["cusum_atras"] = cusum(e, atras=True)
    out["random_excursions"] = random_excursions(e)
    out["random_excursions_variant"] = random_excursions_variant(e)
    return out


def correr_nist(draws, sp, modo="paridad", B=200, seed=0, dispositivo="numpy", **kw):
    """
    Suite sobre los sorteos reales y, si B>0, calibración Monte Carlo contra B conjuntos justos simulados con el nulo
    físico exacto (mismo N, misma codificación). Devuelve DataFrame: prueba, p_analitico, p_mc, n_bits, calibrado, nota.
    p_mc = (1 + #{p_sim <= p_obs}) / (B_validos + 1).
    """
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    e = bits_desde_valores(vals, sp, modo)
    obs = correr_suite(e, **kw)
    nombres = list(obs)
    pmc = {k: float("nan") for k in nombres}
    nvalid = {k: 0 for k in nombres}
    if B and B > 0:
        lotes = nf.generar_lotes(sp, int(B), len(vals), seed=seed, dispositivo=dispositivo)
        sim = {k: [] for k in nombres}
        for b in range(int(B)):
            r = correr_suite(bits_desde_valores(lotes[b], sp, modo), **kw)
            for k in nombres:
                sim[k].append(r[k])
        for k in nombres:
            z = np.array(sim[k], float)
            z = z[np.isfinite(z)]
            if len(z) >= 19 and np.isfinite(obs[k]):
                pmc[k] = float((1 + (z <= obs[k]).sum()) / (len(z) + 1))
                nvalid[k] = len(z)
    filas = []
    for k in nombres:
        nota = "" if np.isfinite(obs[k]) else "no aplica: flujo demasiado corto para esta prueba"
        p_final, metodo = pmc[k], "MC empírico"
        if B and np.isfinite(obs[k]) and np.isfinite(pmc[k]):
            z = np.array(sim[k], float)
            z = z[np.isfinite(z)]
            # p calibrado: cola de -ln(p) por GPD (o empírico si no hay excesos suficientes). Se reporta el MAYOR entre
            # el analítico y el calibrado: las aproximaciones chi2/normal de NIST son malas en las colas con flujos
            # cortos (se vio p=1.7e-4 con datos justos en la plantilla no solapada), y la nula simulada lo corrige.
            s_obs = -math.log(max(obs[k], 1e-300))
            s_z = -np.log(np.clip(z, 1e-300, 1))
            r = nf.p_extremo(s_z, s_obs, "derecha", q_umbral=0.8 if len(z) < 500 else 0.9, B_gof=100)
            # 3.0: p_final es el p CALIBRADO contra el nulo físico exacto (no el asintótico de bits i.i.d.: una lotería
            # sin reemplazo no es un flujo de bits independientes). El máx(analítico, calibrado) queda aparte como
            # `p_conservador`, solo informativo.
            p_cal = float(r["p"])
            p_final = p_cal
            metodo = "calibrado vs nulo físico (" + r["metodo"] + ")"
            p_cons = float(max(obs[k], p_cal))
        else:
            p_cons = p_final
        filas.append({"prueba": k, "p_analitico": obs[k], "p_mc": pmc[k], "p_final": p_final, "p_conservador": p_cons,
                      "metodo_p": metodo,
                      "B_validos": nvalid[k], "n_bits": len(e), "calibrado": bool(B and np.isfinite(pmc[k])),
                      "nota": nota})
    df = pd.DataFrame(filas)
    df.attrs.update({"juego": sp.clave, "modo": modo, "n_bits": len(e)})
    return df
