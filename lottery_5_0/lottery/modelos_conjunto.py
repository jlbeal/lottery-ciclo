#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modelos_conjunto.py - CAPA 4 (2.0-thesis): modelos de conjunto, evaluación anidada y pruebas de superioridad.

Todos los modelos predicen la probabilidad marginal de cada salida (K = V para subset, n*V para posicional) del
sorteo t usando SOLO sorteos anteriores (ventanas causales). La pérdida por sorteo es la log-loss de Bernoulli sumada
sobre K y la referencia es la distribución uniforme (p0). d_t = L_unif - L_modelo (>0 = el modelo mejora).

Modelos:
* Uniforme (referencia), EWMA (frecuencia exponencial encogida hacia p0),
* DeepSets (NumPy puro, con retropropagación manual y Adam): z = sum_{bolas en ventana} E[bola] (suma = invariante a
  permutación), h = tanh(z + b1), logit = h W2 + b2 con b2 = logit(p0) y W2 = 0 al inicio (arranca EXACTAMENTE en el
  nulo; solo se aparta si la validación lo premia),
* SetTransformer (solo si hay PyTorch; atención sobre los tokens de la ventana). NO pudo ejecutarse en el entorno de
  desarrollo (sin torch): su prueba se omite sin torch y debe verificarse en la máquina con GPU.

Evaluación: walk-forward ANIDADO (bloque externo expansivo; la selección de hiperparámetros usa solo el último tramo del
entrenamiento externo; después reajuste y predicción del bloque). Contraste frente a la referencia: Reality Check de
White y SPA de Hansen con bootstrap estacionario (Politis-Romano), ganancia de información (bits por sorteo) y prueba
binomial de estabilidad sobre los bloques externos (aproximada: supone P(d>0)=0.5 bajo H0 por bloque; la calibración
exacta se hace con el nulo simulado en validacion_negativa). Ensamble jerárquico: BMA dentro de familia y Hedge entre
familias, con pesos calculados en línea solo con pérdidas pasadas.
"""
import math
from math import comb

import numpy as np
from scipy import stats

import games_spec as gs

try:
    import torch
except Exception:
    torch = None


def texto_contraste(contraste, alpha=0.05):
    """Redacción según el resultado: solo habla de evidencia si el p del SPA consistente es < alpha (p=1 NO es evidencia)."""
    nan = float("nan")
    p_spa, p_rc = contraste.get("p_SPA_consistente", nan), contraste.get("p_RC", nan)
    cifras = "SPA consistente p=%.3g, RC p=%.3g" % (p_spa, p_rc)
    if p_spa == p_spa and p_spa < alpha:
        return ("Evidencia de superioridad sobre el azar (%s). Esto es evidencia de desviación respecto al mecanismo nulo "
                "bajo estas pruebas y periodos." % cifras)
    return ("Sin evidencia de superioridad sobre el azar (%s; α=%g). Ausencia de evidencia no demuestra equidad: "
            "ver potencia/efecto mínimo detectable." % (cifras, alpha))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _logloss_sorteo(P, Y, eps=1e-9):
    P = np.clip(P, eps, 1 - eps)
    return -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).sum(axis=1)


def ventana_suma(Y, w):
    """X[t] = suma de Y[t-w:t] (causal; ceros al inicio). (N,K)."""
    c = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, axis=0)])
    idx = np.arange(len(Y))
    return c[idx] - c[np.maximum(idx - w, 0)]


# ---------------------------------------------------------------------------------------------- modelos
class Uniforme:
    nombre, familia = "Uniforme", "referencia"

    def __init__(self, p0, **hp):
        self.p0 = np.asarray(p0, float)

    def fit(self, Y, idx):
        return self

    def predict(self, Y, idx):
        return np.tile(self.p0, (len(idx), 1))


class EWMA:
    nombre, familia = "EWMA", "frecuencia"

    def __init__(self, p0, vida=200, encoge=0.5, **hp):
        self.p0, self.vida, self.encoge = np.asarray(p0, float), float(vida), float(encoge)

    def fit(self, Y, idx):
        return self

    def predict(self, Y, idx):
        a = 1 - 0.5 ** (1.0 / self.vida)
        N, K = Y.shape
        E = np.tile(self.p0, (N + 1, 1))
        e = self.p0.copy()
        for t in range(N):
            E[t] = e
            e = e + a * (Y[t] - e)
        P = self.p0 + self.encoge * (E[np.asarray(idx)] - self.p0)
        return np.clip(P, 1e-6, 1 - 1e-6)


class DeepSets:
    nombre, familia = "DeepSets", "conjunto"

    def __init__(self, p0, ventana=20, d=8, l2=1e-2, epocas=120, lr=0.02, seed=0, **hp):
        self.p0, self.w, self.d, self.l2 = np.asarray(p0, float), int(ventana), int(d), float(l2)
        self.ep, self.lr, self.seed = int(epocas), float(lr), int(seed)
        self.ok = False

    def _X(self, Y):
        X = ventana_suma(Y, self.w)
        return (X - self.w * self.p0) / math.sqrt(self.w * 0.25 + 1e-9)

    def fit(self, Y, idx):
        rng = np.random.default_rng(self.seed)
        X, T = self._X(Y)[np.asarray(idx)], Y[np.asarray(idx)]
        n, K = T.shape
        self.E = rng.normal(0, 0.1, (K, self.d))
        self.b1 = np.zeros(self.d)
        self.W2 = np.zeros((self.d, K))
        self.b2 = _logit(self.p0)
        par = [self.E, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in par]
        v = [np.zeros_like(p) for p in par]
        cut = int(n * 0.85)                                     # parada temprana interna (solo pasado del entrenamiento)
        mejor, mejor_par = np.inf, [p.copy() for p in par]
        for it in range(1, self.ep + 1):
            Xa, Ta = X[:cut], T[:cut]
            h = np.tanh(Xa @ self.E + self.b1)
            Pp = _sig(h @ self.W2 + self.b2)
            dL = (Pp - Ta) / len(Xa)
            gW2 = h.T @ dL + self.l2 * self.W2
            gb2 = dL.sum(0)
            dpre = (dL @ self.W2.T) * (1 - h ** 2)
            gE = Xa.T @ dpre + self.l2 * self.E
            gb1 = dpre.sum(0)
            for i, (p, g) in enumerate(zip(par, [gE, gb1, gW2, gb2])):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= self.lr * (m[i] / (1 - 0.9 ** it)) / (np.sqrt(v[i] / (1 - 0.999 ** it)) + 1e-8)
            if cut < n and it % 5 == 0:
                lv = _logloss_sorteo(_sig(np.tanh(X[cut:] @ self.E + self.b1) @ self.W2 + self.b2), T[cut:]).mean()
                if lv < mejor:
                    mejor, mejor_par = lv, [p.copy() for p in par]
        if cut < n and mejor < np.inf:
            lu = _logloss_sorteo(np.tile(self.p0, (n - cut, 1)), T[cut:]).mean()
            if mejor >= lu:                                    # no supera al nulo en validación interna: volver al nulo
                self.W2[:] = 0
                self.b2 = _logit(self.p0)
            else:
                self.E, self.b1, self.W2, self.b2 = mejor_par
        self.ok = True
        return self

    def predict(self, Y, idx):
        X = self._X(Y)[np.asarray(idx)]
        return np.clip(_sig(np.tanh(X @ self.E + self.b1) @ self.W2 + self.b2), 1e-6, 1 - 1e-6)


if torch is not None:
    class SetTransformer:                                       # SIN PROBAR en el entorno de desarrollo (sin torch)
        nombre, familia = "SetTransformer", "conjunto"

        def __init__(self, p0, ventana=10, d=16, cabezas=2, epocas=40, lr=3e-3, l2=1e-3, seed=0, n=None, **hp):
            self.p0, self.w, self.d, self.h, self.ep, self.lr, self.l2, self.seed = \
                np.asarray(p0, float), int(ventana), int(d), int(cabezas), int(epocas), float(lr), float(l2), int(seed)
            self.n = n

        def _tokens(self, Y):
            N, K = Y.shape
            n = int(round(Y[0].sum())) if self.n is None else self.n
            tok = np.full((N, self.w * n), K, dtype=np.int64)    # K = relleno
            for t in range(N):
                lo = max(0, t - self.w)
                ids = np.concatenate([np.flatnonzero(Y[s]) for s in range(lo, t)]) if t > lo else np.array([], int)
                tok[t, :len(ids)] = ids[: self.w * n]
            return torch.as_tensor(tok)

        def _build(self, K):
            torch.manual_seed(self.seed)
            self.emb = torch.nn.Embedding(K + 1, self.d, padding_idx=K)
            self.att = torch.nn.MultiheadAttention(self.d, self.h, batch_first=True)
            self.ff = torch.nn.Sequential(torch.nn.Linear(self.d, self.d), torch.nn.ReLU())
            self.out = torch.nn.Linear(self.d, K)
            torch.nn.init.zeros_(self.out.weight)
            with torch.no_grad():
                self.out.bias.copy_(torch.as_tensor(_logit(self.p0), dtype=torch.float32))
            self.mods = torch.nn.ModuleList([self.emb, self.att, self.ff, self.out])

        def _fwd(self, tok, K):
            mask = tok == K
            allpad = mask.all(1)
            mask = mask.clone()
            mask[allpad, 0] = False
            x = self.emb(tok)
            a, _ = self.att(x, x, x, key_padding_mask=mask)
            x = x + a
            x = x + self.ff(x)
            keep = (~(tok == K)).unsqueeze(-1).float()
            pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
            return self.out(pooled)

        def fit(self, Y, idx):
            K = Y.shape[1]
            self._build(K)
            tok = self._tokens(Y)
            idx = np.asarray(idx)
            T = torch.as_tensor(Y[idx], dtype=torch.float32)
            opt = torch.optim.Adam(self.mods.parameters(), lr=self.lr, weight_decay=self.l2)
            for _ in range(self.ep):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self._fwd(tok[idx], K), T, reduction="none").sum(1).mean()
                loss.backward()
                opt.step()
            self.K = K
            return self

        def predict(self, Y, idx):
            tok = self._tokens(Y)
            with torch.no_grad():
                P = torch.sigmoid(self._fwd(tok[np.asarray(idx)], self.K)).numpy()
            return np.clip(P, 1e-6, 1 - 1e-6)
else:
    SetTransformer = None


# ---------------------------------------------------------------------------------------------- verosimilitud conjunta
# Corrección 3.0: la pérdida Bernoulli marginal (suma de log-loss por número) trata cada número como un ensayo
# independiente y NO es la probabilidad de la combinación sorteada, que en Melate/Chispazo es un subconjunto SIN
# reemplazo de tamaño fijo. Aquí se evalúa la probabilidad CONJUNTA exacta del subconjunto bajo el modelo de
# Bernoulli condicionado a la cardinalidad n ("conditional Poisson"): con odds w_i = p_i/(1-p_i),
#       P(S) = prod_{i in S} w_i / e_n(w),     e_n = polinomio simétrico elemental de grado n.
# Con p uniforme (p_i = n/V) da exactamente 1/C(V, n). Para juegos posicionales (Tris, Gana-Gato) las posiciones son
# independientes con reemplazo y la conjunta es el producto de categóricas por posición (también exacta).
def log_esimetrico(W, n):
    """log e_n(w) por fila de W (T,K), por programación dinámica estable (reescala por la media de cada fila)."""
    W = np.atleast_2d(np.asarray(W, float))
    T, K = W.shape
    c = W.mean(axis=1, keepdims=True)
    Ws = W / c
    E = np.zeros((T, n + 1))
    E[:, 0] = 1.0
    for i in range(K):
        E[:, 1:] = E[:, 1:] + Ws[:, i:i + 1] * E[:, :-1]
    return np.log(E[:, n]) + n * np.log(c[:, 0])


def loglik_conjunta(P, Y, sp, eps=1e-9):
    """log P(combinación sorteada) por sorteo (T,), nats. P, Y: (T,K) probabilidades marginales e indicadores."""
    sp = gs.spec(sp)
    P = np.atleast_2d(np.asarray(P, float))
    Y = np.atleast_2d(np.asarray(Y, float))
    if sp.tipo == "subset":
        P = np.clip(P, eps, 1 - eps)
        lw = np.log(P / (1 - P))
        return (Y * lw).sum(1) - log_esimetrico(np.exp(lw), sp.n)
    ll = np.zeros(len(P))
    for j in range(sp.n):
        B = np.clip(P[:, j * sp.V:(j + 1) * sp.V], eps, None)
        B = B / B.sum(1, keepdims=True)
        ll += (Y[:, j * sp.V:(j + 1) * sp.V] * np.log(B)).sum(1)
    return ll


def loglik_conjunta_uniforme(sp):
    sp = gs.spec(sp)
    return -math.log(comb(sp.V, sp.n)) if sp.tipo == "subset" else -sp.n * math.log(sp.V)


def ganancia_conjunta(P, Y, sp):
    """d_t = log P_modelo(S_t) - log P_uniforme(S_t) (nats, >0 = el modelo asigna más probabilidad a lo sorteado)."""
    return loglik_conjunta(P, Y, sp) - loglik_conjunta_uniforme(sp)


REGISTRO_EXTRA = {}          # {nombre: (clase, [hp])}: se llena con gnn_temporal.registrar(); vacío por defecto


def catalogo(p0):
    """Candidatos por modelo: {nombre: (clase, [hiperparámetros])}. SetTransformer solo si hay torch."""
    c = {"Uniforme": (Uniforme, [{}]),
         "EWMA": (EWMA, [{"vida": v, "encoge": e} for v in (50, 200, 1000) for e in (0.25, 0.5)]),
         "DeepSets": (DeepSets, [{"ventana": w, "l2": l} for w in (10, 40) for l in (1e-2, 1e-1)])}
    if SetTransformer is not None:
        c["SetTransformer"] = (SetTransformer, [{"ventana": 10}])
    for nombre, par in REGISTRO_EXTRA.items():      # modelos opt-in (p.ej. GNN 3.0): gnn_temporal.registrar()
        c[nombre] = par
    return c


# ---------------------------------------------------------------------------------------------- walk-forward anidado
def walk_forward_anidado(Y, p0, modelos=None, K_externo=5, min_train=0.4, frac_interna=0.2, seed=0):
    """
    Devuelve dict: d (T, M) = L_unif - L_modelo por sorteo de prueba, nombres, bloque (T,), hp elegidos, P (dict de
    probabilidades de prueba por modelo), Y_test, idx_test.
    """
    Y = np.asarray(Y, float)
    N, K = Y.shape
    cat = catalogo(p0)
    modelos = list(cat) if modelos is None else list(modelos)
    inicio = int(N * min_train)
    bloques = np.array_split(np.arange(inicio, N), K_externo)
    Pt = {m: [] for m in modelos}
    hp_sel = {m: [] for m in modelos}
    idx_all, blq = [], []
    for b, blo in enumerate(bloques):
        tr = np.arange(0, blo[0])
        corte = int(len(tr) * (1 - frac_interna))
        itr, iva = tr[:corte], tr[corte:]
        for m in modelos:
            cls, grid = cat[m]
            mejor, mejor_hp = np.inf, grid[0]
            if len(grid) > 1:
                for hp in grid:
                    pred = cls(p0, seed=seed, **hp).fit(Y, itr).predict(Y, iva)
                    l = _logloss_sorteo(pred, Y[iva]).mean()
                    if l < mejor:
                        mejor, mejor_hp = l, hp
            hp_sel[m].append(mejor_hp)
            Pt[m].append(cls(p0, seed=seed, **mejor_hp).fit(Y, tr).predict(Y, blo))
        idx_all.append(blo)
        blq.append(np.full(len(blo), b))
    idx_all, blq = np.concatenate(idx_all), np.concatenate(blq)
    P = {m: np.vstack(Pt[m]) for m in modelos}
    Yt = Y[idx_all]
    Lu = _logloss_sorteo(np.tile(p0, (len(idx_all), 1)), Yt)
    D = np.column_stack([Lu - _logloss_sorteo(P[m], Yt) for m in modelos])
    return {"d": D, "nombres": modelos, "bloque": blq, "hp": hp_sel, "P": P, "Y_test": Yt, "idx_test": idx_all, "L_unif": Lu}


# ---------------------------------------------------------------------------------------------- inferencia
def _indices_estacionario(n, B, mean_block, rng):
    """Bootstrap estacionario de Politis-Romano: (B, n) índices con bloques de longitud geométrica media mean_block."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    nuevo = rng.random((B, n)) < p
    salto = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(nuevo[:, t], salto[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def ganancia_informacion(d, B=1000, bloque=None, seed=0):
    """Ganancia de información media (bits/sorteo y bits/bola-equivalente no; solo por sorteo) con IC95% estacionario."""
    d = np.asarray(d, float)
    n = len(d)
    bloque = bloque or max(2, int(n ** (1 / 3)))
    rng = np.random.default_rng(seed)
    I = _indices_estacionario(n, B, bloque, rng)
    medias = d[I].mean(1)
    k = 1 / math.log(2)
    return {"IG_bits_por_sorteo": float(d.mean() * k), "IC95_bits": (float(np.quantile(medias, 0.025) * k),
                                                                     float(np.quantile(medias, 0.975) * k))}


def reality_check_spa(D, B=2000, bloque=None, seed=0):
    """
    D (T, M): d_t,k = L_ref - L_k (positivo = modelo mejor que la referencia). H0: ningún modelo es mejor.
    White RC: V = max_k sqrt(T) mean(d_k); p del bootstrap centrado.
    Hansen SPA: estadístico studentizado, con recentrado mu_c = mean si mean >= -sqrt(2 var loglogT / T), si no 0
    (modelos claramente peores no inflan el p). Devuelve p_RC, p_SPA_consistente, p_SPA_inferior, p_SPA_superior.
    """
    D = np.asarray(D, float)
    T, M = D.shape
    bloque = bloque or max(2, int(T ** (1 / 3)))
    rng = np.random.default_rng(seed)
    I = _indices_estacionario(T, B, bloque, rng)
    dbar = D.mean(0)
    # desviación de sqrt(T)*mean estimada por el propio bootstrap estacionario (HAC implícita)
    boots = D[I].mean(1)                                         # (B, M)
    sd = np.sqrt(T) * boots.std(0, ddof=1)
    sd = np.maximum(sd, 1e-12)
    V_rc = float(np.max(np.sqrt(T) * dbar))
    p_rc = float(((np.sqrt(T) * (boots - dbar)).max(1) >= V_rc).mean())
    p_rc = (p_rc * B + 1) / (B + 1)
    Tspa = float(max(np.max(np.sqrt(T) * dbar / sd), 0.0))
    umbral = -np.sqrt(2 * (sd ** 2 / T) * math.log(math.log(max(T, 3))))
    out = {"p_RC": p_rc, "n_modelos": M}
    # media supuesta bajo H0 en el mundo bootstrap (Hansen 2005): consistente = d si el modelo es claramente peor
    # (d <= -A_T), si no 0; inferior = min(d,0); superior = 0. Orden de p: inferior <= consistente <= superior.
    for nom, mu in (("consistente", np.where(dbar <= umbral, dbar, 0.0)), ("inferior", np.minimum(dbar, 0.0)),
                    ("superior", np.zeros(M))):
        Z = np.sqrt(T) * (boots - dbar + mu) / sd
        out[f"p_SPA_{nom}"] = float(((np.maximum(Z.max(1), 0.0) >= Tspa).sum() + 1) / (B + 1))
    out["V_RC"], out["T_SPA"] = V_rc, Tspa
    return out


def estabilidad_binomial(d, bloque):
    """Por modelo: #bloques externos con ganancia media >0, y p binomial unilateral (H0: P=0.5 por bloque)."""
    d = np.asarray(d, float)
    d = d[:, None] if d.ndim == 1 else d
    bl = np.asarray(bloque)
    ub = np.unique(bl)
    res = []
    for j in range(d.shape[1]):
        pos = sum(d[bl == b, j].mean() > 0 for b in ub)
        res.append({"bloques_pos": int(pos), "bloques": len(ub),
                    "p_binomial": float(stats.binomtest(int(pos), len(ub), 0.5, alternative="greater").pvalue)})
    return res


# ---------------------------------------------------------------------------------------------- ensamble
def _pesos_en_linea(L, eta):
    """L (T,M) pérdidas; pesos w_t (T,M) con solo L[:t]. exp(-eta * pérdida acumulada) normalizado."""
    cum = np.vstack([np.zeros((1, L.shape[1])), np.cumsum(L, axis=0)[:-1]])
    a = -eta * cum
    a -= a.max(1, keepdims=True)
    w = np.exp(a)
    return w / w.sum(1, keepdims=True)


def ensamble_jerarquico(P, Y, familias, eta_hedge=None):
    """
    P: dict nombre -> (T,K) probabilidades de prueba (orden temporal). familias: dict nombre -> familia.
    BMA (eta=1) dentro de cada familia y Hedge (eta = sqrt(8 ln G / T) / Lmax) entre familias; pesos en línea.
    Devuelve dict: P_ens, loss_ens (T,), pesos_familia (T,G), familias.
    """
    Y = np.asarray(Y, float)
    T = len(Y)
    fams = sorted(set(familias.values()))
    Pf, Lf = [], []
    for f in fams:
        miembros = [m for m in P if familias[m] == f]
        L = np.column_stack([_logloss_sorteo(P[m], Y) for m in miembros])
        W = _pesos_en_linea(L, 1.0)
        Pm = sum(W[:, [i]] * P[m] for i, m in enumerate(miembros))
        Pf.append(Pm)
        Lf.append(_logloss_sorteo(Pm, Y))
    Lf = np.column_stack(Lf)
    G = len(fams)
    eta = eta_hedge if eta_hedge is not None else math.sqrt(8 * math.log(max(G, 2)) / T) / max(Lf.max(), 1e-9)
    Wf = _pesos_en_linea(Lf, eta)
    Pe = sum(Wf[:, [g]] * Pf[g] for g in range(G))
    return {"P_ens": Pe, "loss_ens": _logloss_sorteo(Pe, Y), "pesos_familia": Wf, "familias": fams}


# ---------------------------------------------------------------------------------------------- orquestador
def correr_capa4(draws, sp, K_externo=5, min_train=0.4, B_boot=1000, seed=0, modelos=None):
    """Capa 4 completa sobre un juego. Devuelve dict con tabla de modelos, SPA/RC, ensamble y avisos."""
    import pandas as pd
    sp = gs.spec(sp)
    Y = gs.indicadores(gs.valores(draws, sp), sp).astype(float)
    p0 = gs.uniforme_vector(sp)
    wf = walk_forward_anidado(Y, p0, modelos, K_externo, min_train, seed=seed)
    nombres, D = wf["nombres"], wf["d"]
    fam = {m: catalogo(p0)[m][0].familia for m in nombres}
    est = estabilidad_binomial(D, wf["bloque"])
    filas = []
    for j, m in enumerate(nombres):
        ig = ganancia_informacion(D[:, j], B_boot, seed=seed)
        dj = ganancia_conjunta(wf["P"][m], wf["Y_test"], sp)
        igj = ganancia_informacion(dj, B_boot, seed=seed)
        filas.append({"modelo": m, "familia": fam[m], **ig, **est[j],
                      "IG_conjunta_bits": igj["IG_bits_por_sorteo"], "IC95_conjunta_bits": igj["IC95_bits"]})
    cand = [j for j, m in enumerate(nombres) if m != "Uniforme"]
    contraste = reality_check_spa(D[:, cand], B_boot, seed=seed) if cand else {}
    ens = ensamble_jerarquico(wf["P"], wf["Y_test"], fam)
    d_ens = wf["L_unif"] - ens["loss_ens"]
    ig_e = ganancia_informacion(d_ens, B_boot, seed=seed)
    return {"modelos": pd.DataFrame(filas), "contraste": contraste, "ensamble": {**ig_e, "pesos_medios_familia":
            dict(zip(ens["familias"], ens["pesos_familia"].mean(0).round(4)))}, "walk_forward": wf,
            "texto": texto_contraste(contraste)}
