"""
deteccion_temporal.py — LOTTERY 5.0, Fase 4: expansión temporal y combinatoria con control explícito de multiplicidad.

Detectores sobre la matriz de indicadores Y (N, K) (bola k presente en el sorteo t), con H0: Y_tk ~ Bernoulli(p0) i.i.d.:
  - "salto"      : cambio súbito persistente (el nivel cambia en t* y se mantiene hasta el final). LR Bernoulli máximo sobre t*.
  - "tendencia"  : cambio gradual. Estadístico de tendencia lineal (Cochran-Armitage) z².
  - "burbuja"    : exceso/defecto TRANSITORIO en un intervalo interior [a,b) con b<N. LR Bernoulli máximo sobre ventanas.
Persistente vs transitorio: el hallazgo "salto" exige que el segmento llegue al final; "burbuja" exige intervalo interior.
Multiplicidad: p ajustado Westfall-Young maxT SOBRE LAS K BOLAS dentro de cada familia de detector (el máximo sobre t*/ventanas
ya está dentro del estadístico y su nula se simula completa), y Bonferroni entre las 3 familias (declarado, conservador).

Dependencia combinatoria: trios_dado_marginales condiciona en márgenes de fila y columna (curveball, igual que
signal_discovery.crt_pares_dado_marginales), de modo que un sesgo MARGINAL no se confunde con interacción de orden 3.

validar_deteccion mide, con escenarios sintéticos de verdad conocida, FPR y potencia (IC Clopper-Pearson). Nada se
declara "validado": se reporta lo medido.
"""
from __future__ import annotations

import numpy as np

import games_spec as gs
import multiplicidad as mu

FAMILIAS = ("salto", "tendencia", "burbuja")
VENTANAS_BURBUJA = (20, 40, 80, 160)


def _ll(x, n, p):
    """Log-verosimilitud Bernoulli de x éxitos en n con prob p (0·log0 = 0)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return x * np.log(p) + (n - x) * np.log1p(-p)


def stat_salto(Y, minseg=30):
    """(K,) LR máximo de cambio persistente en t* (sufijo vs prefijo) y (K,) índice t*."""
    N, K = Y.shape
    c = np.vstack([np.zeros((1, K)), np.cumsum(Y, 0)])
    T = np.arange(minseg, N - minseg + 1)
    if len(T) == 0:
        return np.zeros(K), np.zeros(K, int)
    x1, n1 = c[T], T[:, None].astype(float)
    x2, n2 = c[N] - c[T], (N - T)[:, None].astype(float)
    pa, pb, p = x1 / n1, x2 / n2, c[N] / N
    lr = 2 * (_ll(x1, n1, pa) + _ll(x2, n2, pb) - _ll(x1, n1, p) - _ll(x2, n2, p))
    i = lr.argmax(0)
    return lr[i, np.arange(K)], T[i]


def stat_tendencia(Y, p0):
    """(K,) z² de tendencia lineal bajo H0 Bernoulli(p0) conocida."""
    N = Y.shape[0]
    t = np.arange(N) - (N - 1) / 2.0
    z = (t[:, None] * (Y - p0)).sum(0) / np.sqrt(p0 * (1 - p0) * (t ** 2).sum())
    return z ** 2, np.sign(z)


def stat_burbuja(Y, p0, ventanas=VENTANAS_BURBUJA):
    """(K,) LR máximo de intervalo INTERIOR (a>0 y b<N) frente al RESTO de la serie (así un sesgo constante, que no es
    temporal, no se marca), bilateral, y (K,2) ventana (w, inicio)."""
    N, K = Y.shape
    c = np.vstack([np.zeros((1, K)), np.cumsum(Y, 0)])
    best = np.zeros(K)
    arg = np.zeros((K, 2), int)
    for w in ventanas:
        if w >= N - 1:
            continue
        a = np.arange(1, N - w)              # a>=1 y b=a+w<=N-1  →  interior estricto
        x = c[a + w] - c[a]
        xt = c[N]
        xc, nc = xt - x, float(N - w)
        lr = 2 * (_ll(x, w, x / w) + _ll(xc, nc, xc / nc) - _ll(xt, N, xt / N))   # ventana vs resto (no vs p0)
        i = lr.argmax(0)
        v = lr[i, np.arange(K)]
        m = v > best
        best = np.where(m, v, best)
        arg[m] = np.column_stack([np.full(m.sum(), w), a[i][m]])
    return best, arg


def _estadisticos(Y, p0, minseg, ventanas):
    return {"salto": stat_salto(Y, minseg)[0], "tendencia": stat_tendencia(Y, p0)[0],
            "burbuja": stat_burbuja(Y, p0, ventanas)[0]}


def _nula_lote(args):
    """Réplicas nulas con índices [b0, b1): cada réplica tiene su semilla propia → independiente del reparto entre núcleos."""
    clave, N, b0, b1, seed, minseg, ventanas = args
    sp = gs.spec(clave)
    out = {f: np.empty((b1 - b0, sp.K)) for f in FAMILIAS}
    for i, b in enumerate(range(b0, b1)):
        Yb = gs.indicadores(gs.simular_sorteos(sp, N, seed=seed * 100003 + b), sp)
        s = _estadisticos(Yb, sp.p0, minseg, ventanas)
        for f in FAMILIAS:
            out[f][i] = s[f]
    return out


def _nula(sp, N, B, seed, minseg, ventanas, nucleos=1):
    import paralelo
    n = paralelo.nucleos_utiles(nucleos)
    cortes = np.linspace(0, B, max(1, min(n, B)) + 1).astype(int)
    tareas = [(sp.clave, N, int(cortes[i]), int(cortes[i + 1]), seed, minseg, ventanas) for i in range(len(cortes) - 1)]
    partes = paralelo.mapear(_nula_lote, tareas, n)
    return {f: np.vstack([p[f] for p in partes]) for f in FAMILIAS}


def detectar(draws, sp, B=200, seed=0, alpha=0.05, minseg=30, ventanas=VENTANAS_BURBUJA, nucleos=1):
    """Aplica los 3 detectores. Devuelve dict con tabla por (familia, bola), p ajustado maxT intra-familia y p_global por
    familia con Bonferroni entre familias. Cada hallazgo informa si es persistente o transitorio."""
    import pandas as pd
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    N, K = Y.shape
    if N < 2 * minseg + 10:
        raise ValueError(f"muy pocos sorteos ({N}) para minseg={minseg}")
    obs = _estadisticos(Y, sp.p0, minseg, ventanas)
    nul = _nula(sp, N, B, seed, minseg, ventanas, nucleos)
    conc = draws["concurso"].to_numpy() if "concurso" in draws else np.arange(1, N + 1)
    _, tst = stat_salto(Y, minseg)
    _, sg = stat_tendencia(Y, sp.p0)
    _, arg = stat_burbuja(Y, sp.p0, ventanas)
    filas, glob = [], {}
    nfam = len(FAMILIAS)
    for f in FAMILIAS:
        padj = mu.westfall_young_maxT(obs[f], nul[f])
        pg = float((1 + (nul[f].max(1) >= obs[f].max()).sum()) / (B + 1))
        glob[f] = {"p": pg, "p_bonferroni_familias": min(1.0, pg * nfam), "max": float(obs[f].max())}
        for k in range(K):
            r = {"familia": f, "salida": k, "estadistico": float(obs[f][k]), "p_maxT": float(padj[k]),
                 "p_bonferroni_familias": float(min(1.0, padj[k] * nfam))}
            if f == "salto":
                r.update(persistencia="persistente", concurso_cambio=int(conc[tst[k]]),
                         delta=float(Y[tst[k]:, k].mean() - Y[:tst[k], k].mean()))
            elif f == "tendencia":
                r.update(persistencia="gradual", concurso_cambio=None, delta=float(sg[k]))
            else:
                w, a = int(arg[k, 0]), int(arg[k, 1])
                r.update(persistencia="transitorio", concurso_cambio=int(conc[a]) if w else None,
                         delta=float(Y[a:a + w, k].mean() - sp.p0) if w else float("nan"))
            filas.append(r)
    tabla = pd.DataFrame(filas).sort_values("p_maxT").reset_index(drop=True)
    sig = tabla[tabla["p_bonferroni_familias"] < alpha]
    p_min = nfam / (B + 1.0)
    return {"p_minimo_alcanzable": p_min, "sin_resolucion": bool(p_min >= alpha),
            "tabla": tabla, "global": glob, "n_significativos": int(len(sig)), "alpha": alpha, "B": B, "N": N,
            "metodo": "MC maxT intra-familia (bolas) + Bonferroni entre 3 familias; nula = sorteos justos simulados",
            "advertencia": "Un hallazgo temporal describe un patrón en la serie; no identifica su causa (asociación ≠ causalidad)."}


# ───────────────────────── Dependencia combinatoria condicionada en márgenes ─────────────────────────
def _triples(K, max_triples, seed):
    from itertools import combinations
    T = np.array(list(combinations(range(K), 3)), dtype=int)
    if len(T) > max_triples:
        rng = np.random.default_rng(seed)
        T = T[np.sort(rng.choice(len(T), max_triples, replace=False))]
    return T


def _stat_trios(Y, T, f, N, esperado=True):
    c3 = (Y[:, T[:, 0]] * Y[:, T[:, 1]] * Y[:, T[:, 2]]).sum(0)
    E = f[T[:, 0]] * f[T[:, 1]] * f[T[:, 2]] / N ** 2
    return float(((c3 - E) ** 2 / np.maximum(E, 1e-9)).sum())


def trios_dado_marginales(draws, sp, B=60, seed=0, max_triples=4000, trades_por_sorteo=5):
    """¿Hay interacción de orden 3 más allá de los márgenes (n por sorteo y frecuencia por bola)? Nula curveball."""
    import signal_discovery as sd
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"aplica": False, "nota": "los tríos solo se definen en juegos de subconjunto"}
    vals = gs.valores(draws, sp) - sp.vmin
    N, K = len(vals), sp.V
    filas = [set(map(int, r)) for r in vals]
    T = _triples(K, max_triples, seed)

    def stat(fs):
        Y = np.zeros((N, K))
        for i, s in enumerate(fs):
            Y[i, list(s)] = 1
        return _stat_trios(Y, T, Y.sum(0), N)
    obs = stat(filas)
    rng = np.random.default_rng(seed)
    base = [set(s) for s in filas]
    nul = np.empty(B)
    for b in range(B):
        base = sd._curveball(base, K, trades_por_sorteo * N, rng)
        nul[b] = stat(base)
    p = float((1 + (nul >= obs).sum()) / (B + 1))
    return {"aplica": True, "estadistico": obs, "p": p, "B": B, "n_trios": int(len(T)),
            "muestreados": bool(len(T) < K * (K - 1) * (K - 2) // 6),
            "nula_media": float(nul.mean()), "nula_sd": float(nul.std(ddof=1)),
            "z_vs_nula": float((obs - nul.mean()) / (nul.std(ddof=1) + 1e-12)),
            "pregunta": "¿Los tríos tienen interacción propia más allá de las frecuencias marginales?"}


# ───────────────────────── Validación con escenarios de verdad conocida ─────────────────────────
ESCENARIOS = ("nulo", "salto", "deriva", "burbuja", "solo_marginal")


def _clopper(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def _escenario(sp, N, esc, seed, f):
    import simulador_escenarios as se
    d = se._base(sp.clave, N, seed)
    rng = np.random.default_rng(seed + 31)
    bola = sp.vmin + 3
    if esc == "nulo":
        return d
    if esc == "salto":
        return se._sesgar(d, sp, np.arange(int(0.6 * N), N), bola, f, rng)
    if esc == "burbuja":
        return se._sesgar(d, sp, np.arange(int(0.4 * N), int(0.4 * N) + max(40, N // 10)), bola, f, rng)
    if esc == "deriva":
        # intensidad creciente en 4 tramos consecutivos (aprox. gradual)
        for j, ff in enumerate(np.linspace(1.0, f, 5)[1:]):
            lo, hi = int((0.2 + 0.2 * j) * N), int((0.4 + 0.2 * j) * N)
            d = se._sesgar(d, sp, np.arange(lo, hi), bola, ff, rng)
        return d
    if esc == "solo_marginal":
        return se._sesgar(d, sp, np.arange(N), bola, f, rng)
    raise ValueError(esc)


def validar_deteccion(juego="Chispazo", N=600, reps=40, B=60, seed=0, alpha=0.05, f=4.0, escenarios=ESCENARIOS):
    """Tasa de rechazo (p_bonferroni_familias<α para alguna bola/familia) por escenario con IC Clopper-Pearson, y la
    familia que más rechaza. Interpretación: 'nulo' y 'solo_marginal' deben dar ≈α (un sesgo constante no es un cambio
    temporal); 'salto', 'deriva', 'burbuja' miden potencia a la intensidad f."""
    sp = gs.spec(juego)
    out = {}
    for esc in escenarios:
        rech, fams = 0, {x: 0 for x in FAMILIAS}
        for r in range(reps):
            d = _escenario(sp, N, esc, seed * 7919 + r, f)
            res = detectar(d, sp, B=B, seed=seed + r, alpha=alpha)
            t = res["tabla"]
            ok = t[t["p_bonferroni_familias"] < alpha]
            if len(ok):
                rech += 1
                for x in set(ok["familia"]):
                    fams[x] += 1
        lo, hi = _clopper(rech, reps)
        out[esc] = {"tasa": rech / reps, "ic95": (lo, hi), "reps": reps, "por_familia": fams}
    return {"juego": sp.clave, "N": N, "B": B, "alpha": alpha, "intensidad": f, "resultados": out,
            "lectura": "Se reporta lo medido; con B y reps pequeños los IC son anchos y no permiten afirmar calibración."}


def informe_md(val):
    L = [f"# Validación de detección temporal — {val['juego']} (N={val['N']}, B={val['B']}, α={val['alpha']}, f={val['intensidad']})",
         "", "| Escenario | Tasa rechazo | IC95 | Familias que rechazan |", "|---|---|---|---|"]
    for k, v in val["resultados"].items():
        L.append(f"| {k} | {v['tasa']:.3f} | [{v['ic95'][0]:.3f}, {v['ic95'][1]:.3f}] | {v['por_familia']} |")
    L += ["", val["lectura"]]
    return "\n".join(L)
