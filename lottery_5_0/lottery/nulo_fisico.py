#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nulo_fisico.py - CAPA 1: modelo nulo físico exacto y calibración de colas.

* Simulador exacto por juego: subset = n bolas DISTINTAS de V (muestreo SIN reemplazo, uniforme sobre las C(V,n)
  combinaciones); posicional = n posiciones independientes con reemplazo. Se generan LOTES (B conjuntos de N sorteos)
  de una vez: con PyTorch/CUDA (float32) si está disponible y se pide, si no con NumPy. Se prueba que ambos caminos
  tienen la misma ley (marginales y co-ocurrencias) en tests.
* Eras reglamentarias: `simular_eras` encadena tramos (N, V, n) para reproducir cambios históricos de universo o de
  cantidad extraída (se usa en la validación negativa "cambio de reglas").
* Sesiones acopladas: Melate/Revancha/Revanchita son sorteos FÍSICAMENTE independientes que comparten calendario
  (mismo concurso y misma fecha); `simular_acoplado` lo reproduce. No introduce dependencia entre sus bolas.
* Colas extremas: `p_extremo` estima p-valores muy pequeños (p <= ~1e-4) ajustando una Pareto Generalizada (POT) a los
  excesos de la nula simulada, con diagnóstico de ajuste por bootstrap paramétrico. Sin ese ajuste, B sorteos solo
  resuelven p >= 1/(B+1).
Nota: aquí NO se usa importance sampling (solo GPD), y la calidad de la GPD depende de que los excesos sean
suficientes (>= 30) y de que el ajuste no sea rechazado; si falla, la función lo dice y devuelve el p empírico.
"""
import numpy as np
import pandas as pd
from scipy import stats

import games_spec as gs

try:
    import torch
except Exception:                                       # sin PyTorch todo cae a NumPy
    torch = None


def disponibilidad():
    """Qué dispositivo se usaría con dispositivo='auto'."""
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "numpy"


# ----------------------------------------------------------------------------------------------
# Simulación exacta por lotes
# ----------------------------------------------------------------------------------------------
def _lote_numpy(sp, B, N, rng):
    if sp.tipo == "subset":
        out = np.empty((B, N, sp.n), dtype=np.int16)
        paso = max(1, int(4e7 // max(1, N * sp.V)))                 # limita memoria a ~320 MB por trozo
        for b0 in range(0, B, paso):
            b1 = min(B, b0 + paso)
            r = rng.random((b1 - b0, N, sp.V))
            idx = np.argpartition(r, sp.n - 1, axis=2)[:, :, :sp.n]
            out[b0:b1] = np.sort(idx, axis=2) + sp.vmin
        return out
    return (rng.integers(0, sp.V, size=(B, N, sp.n)) + sp.vmin).astype(np.int16)


def _lote_torch(sp, B, N, seed):
    dev = "cuda"
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    if sp.tipo == "subset":
        out = np.empty((B, N, sp.n), dtype=np.int16)
        paso = max(1, int(2e7 // max(1, N * sp.V)))
        for b0 in range(0, B, paso):
            b1 = min(B, b0 + paso)
            r = torch.rand((b1 - b0, N, sp.V), device=dev, generator=g, dtype=torch.float32)
            idx = torch.topk(r, sp.n, dim=2, largest=False).indices
            out[b0:b1] = (torch.sort(idx, dim=2).values + sp.vmin).to("cpu").numpy().astype(np.int16)
        return out
    x = torch.randint(0, sp.V, (B, N, sp.n), device=dev, generator=g)
    return (x + sp.vmin).to("cpu").numpy().astype(np.int16)


def generar_lotes(sp, B, N, seed=0, dispositivo="auto"):
    """(B, N, n) enteros: B conjuntos independientes de N sorteos justos. dispositivo: 'auto' | 'cuda' | 'numpy'."""
    sp = gs.spec(sp)
    if dispositivo == "auto":
        dispositivo = disponibilidad()
    if dispositivo == "cuda":
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("dispositivo='cuda' pedido pero PyTorch/CUDA no está disponible")
        return _lote_torch(sp, B, N, seed)
    return _lote_numpy(sp, B, N, np.random.default_rng(seed))


def simular_eras(sp, eras, seed=0, inicio="2000-01-01"):
    """
    Cambios históricos de reglas. eras = [(N1, V1, n1), (N2, V2, n2), ...] (subset) -> DataFrame con n1..n_max (NaN si
    la era saca menos bolas), 'era', 'concurso', 'fecha', 'sesion'. Para posicional, V y n también pueden cambiar.
    """
    sp = gs.spec(sp)
    rng = np.random.default_rng(seed)
    nmax = max(e[2] for e in eras)
    filas, era_id = [], []
    for k, (Nk, Vk, nk) in enumerate(eras):
        sk = gs.GameSpec(sp.clave, sp.nombre, sp.tipo, nk, Vk, sp.vmin, sp.precio, sp.archivo, sp.arhp, sp.prefijos)
        A = _lote_numpy(sk, 1, Nk, rng)[0].astype(float)
        if nk < nmax:
            A = np.hstack([A, np.full((Nk, nmax - nk), np.nan)])
        filas.append(A)
        era_id += [k] * Nk
    A = np.vstack(filas)
    N = len(A)
    d = pd.DataFrame({"concurso": np.arange(1, N + 1),
                      "fecha": [pd.Timestamp(inicio) + pd.Timedelta(days=3 * i) for i in range(N)],
                      "sesion": sp.sesiones[0], "era": era_id})
    for i in range(nmax):
        d[f"n{i + 1}"] = A[:, i]
    return d


def simular_acoplado(juegos, N, seed=0, inicio="2020-01-01"):
    """Juegos que comparten calendario (p.ej. Melate/Revancha/Revanchita): mismo concurso y fecha, bolas independientes."""
    out = {}
    base = None
    for k, j in enumerate(juegos):
        d = gs.simular_sorteos(j, N, seed=seed * 1009 + k, inicio=inicio)
        if base is None:
            base = d[["concurso", "fecha"]].copy()
        else:
            d["concurso"], d["fecha"] = base["concurso"].to_numpy(), base["fecha"].to_numpy()
        out[gs.spec(j).clave] = d
    return out


# ----------------------------------------------------------------------------------------------
# Colas extremas: Pareto Generalizada (Peaks-Over-Threshold)
# ----------------------------------------------------------------------------------------------
def ajuste_gpd(nula, q_umbral=0.90, min_exc=30, B_gof=200, seed=0):
    """
    Ajusta GPD(xi, sigma) a los excesos de `nula` sobre su cuantil q_umbral. Devuelve dict: u, xi, sigma, n_exc, p_gof
    (bootstrap paramétrico de la distancia de Cramér-von Mises; p_gof pequeño = el ajuste NO es creíble) o None si
    hay menos de min_exc excesos.
    """
    z = np.asarray(nula, float)
    z = z[np.isfinite(z)]
    u = float(np.quantile(z, q_umbral))
    exc = z[z > u] - u
    if len(exc) < min_exc:
        return None
    xi, _, sg = stats.genpareto.fit(exc, floc=0)

    def cvm(x, xi_, sg_):
        x = np.sort(x)
        n = len(x)
        F = np.clip(stats.genpareto.cdf(x, xi_, 0, sg_), 1e-12, 1 - 1e-12)
        i = np.arange(1, n + 1)
        return 1 / (12 * n) + np.sum((F - (2 * i - 1) / (2 * n)) ** 2)

    obs = cvm(exc, xi, sg)
    rng = np.random.default_rng(seed)
    mayor = 0
    for _ in range(B_gof):
        xb = stats.genpareto.rvs(xi, 0, sg, size=len(exc), random_state=rng)
        try:
            xi_b, _, sg_b = stats.genpareto.fit(xb, floc=0)
        except Exception:
            continue
        mayor += cvm(xb, xi_b, sg_b) >= obs
    return {"u": u, "xi": float(xi), "sigma": float(sg), "n_exc": int(len(exc)), "n": int(len(z)),
            "p_gof": float((1 + mayor) / (B_gof + 1))}


def p_extremo(nula, obs, lado="derecha", q_umbral=0.90, min_exc=30, B_gof=200, seed=0, alfa_gof=0.01):
    """
    p-valor de `obs` contra la nula simulada. Si el p empírico es >= 10/n se devuelve tal cual (con corrección +1).
    Si es menor (cola extrema), se usa la GPD ajustada a la cola — salvo que el ajuste falle (pocos excesos o
    p_gof < alfa_gof), caso en que se devuelve el empírico y se avisa. lado: 'derecha' (grande = raro) o 'izquierda'.
    Devuelve dict: p, metodo, p_empirico, gpd (dict o None).
    """
    z = np.asarray(nula, float)
    z = z[np.isfinite(z)]
    if lado == "izquierda":
        z, obs = -z, -obs
    n = len(z)
    p_emp = (1 + int((z >= obs).sum())) / (n + 1)
    if p_emp >= 10.0 / (n + 1):
        return {"p": float(p_emp), "metodo": "empirico", "p_empirico": float(p_emp), "gpd": None}
    g = ajuste_gpd(z, q_umbral, min_exc, B_gof, seed)
    if g is None:
        return {"p": float(p_emp), "metodo": "empirico (GPD no aplicable: pocos excesos)",
                "p_empirico": float(p_emp), "gpd": None}
    if g["p_gof"] < alfa_gof:
        return {"p": float(p_emp), "metodo": f"empirico (GPD rechazada, p_gof={g['p_gof']:.3f})",
                "p_empirico": float(p_emp), "gpd": g}
    # Salvaguardas (5.0): la GPD solo extrapola donde tiene sentido. (a) Con xi<0 la cola tiene extremo finito: si lo observado cae
    # en o más allá de ese extremo, sf=0 y el p se hundiría al piso numérico (1e-300), un artefacto; se devuelve el empírico.
    # (b) Con excesos casi todos repetidos (estadístico discreto) una GPD continua no es un modelo creíble.
    if g["xi"] < 0 and obs >= g["u"] - g["sigma"] / g["xi"]:
        return {"p": float(p_emp), "metodo": "empirico (observado fuera del soporte de la GPD ajustada: p ≤ p empírico, sin resolución)",
                "p_empirico": float(p_emp), "gpd": g}
    exc_obs = z[z > g["u"]]
    if len(exc_obs) and len(np.unique(exc_obs)) < 0.5 * len(exc_obs):
        return {"p": float(p_emp), "metodo": "empirico (estadístico discreto: GPD no aplicable)",
                "p_empirico": float(p_emp), "gpd": g}
    p = (g["n_exc"] / g["n"]) * float(stats.genpareto.sf(max(obs - g["u"], 0.0), g["xi"], 0, g["sigma"]))
    return {"p": float(max(p, 1e-300)), "metodo": "GPD (POT)", "p_empirico": float(p_emp), "gpd": g}
