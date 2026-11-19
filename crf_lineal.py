#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
crf_lineal.py - CRF de cadena lineal de 2 estados (esfera ausente/presente) con funciones GENÉRICAS que sirven con
NumPy y con PyTorch (mismo código: solo usan maximum/log/exp y aritmética), de modo que la matemática se verifica con
NumPy contra enumeración exhaustiva y la misma función se usa dentro de la red LSTM-CRF.

Modelo: y_j in {0,1}, j = 0..V-1 (esferas en orden numérico). Puntaje
    s(y) = sum_j y_j * e_j + sum_j T[y_j, y_{j+1}]
con emisiones e_j (logit de 'presente') y transiciones T (2x2). Con T = 0 los marginales son sigmoid(e_j): el CRF
extiende a la regresión logística solo si aprende acoplamientos entre esferas vecinas.
Aviso: no impone 'exactamente n esferas'; la proyección posterior (`_norm_rows`) lo corrige como en el resto del zoo.
`xp` es el módulo (numpy o torch); T es indexable como T[s][t] (lista de listas o tensor 2x2).
"""


def _lse2(xp, a, b):
    m = xp.maximum(a, b)
    return m + xp.log(xp.exp(a - m) + xp.exp(b - m))


def _adelante(xp, e, T):
    """Mensajes alfa[j] = (a0, a1) y log Z. e:(B,V)."""
    V = e.shape[1]
    a0, a1 = 0.0 * e[:, 0], e[:, 0]
    mens = [(a0, a1)]
    for j in range(1, V):
        n0 = _lse2(xp, a0 + T[0][0], a1 + T[1][0])
        n1 = _lse2(xp, a0 + T[0][1], a1 + T[1][1]) + e[:, j]
        a0, a1 = n0, n1
        mens.append((a0, a1))
    return mens, _lse2(xp, a0, a1)


def _atras(xp, e, T):
    V = e.shape[1]
    b0, b1 = 0.0 * e[:, 0], 0.0 * e[:, 0]
    mens = [None] * V
    mens[V - 1] = (b0, b1)
    for j in range(V - 2, -1, -1):
        n0 = _lse2(xp, T[0][0] + b0, T[0][1] + e[:, j + 1] + b1)
        n1 = _lse2(xp, T[1][0] + b0, T[1][1] + e[:, j + 1] + b1)
        b0, b1 = n0, n1
        mens[j] = (b0, b1)
    return mens


def log_particion(xp, e, T):
    return _adelante(xp, e, T)[1]


def puntaje_gold(xp, e, T, y):
    """Puntaje de la configuración observada y:(B,V) en {0,1} (float)."""
    V = e.shape[1]
    s = (y * e).sum(1)
    for j in range(V - 1):
        a, b = y[:, j], y[:, j + 1]
        s = s + T[0][0] * (1 - a) * (1 - b) + T[0][1] * (1 - a) * b + T[1][0] * a * (1 - b) + T[1][1] * a * b
    return s


def nll(xp, e, T, y):
    """-log p(y) medio sobre el lote."""
    return (log_particion(xp, e, T) - puntaje_gold(xp, e, T, y)).mean()


def marginales(xp, e, T):
    """P(y_j = 1 | entrada) por forward-backward. Devuelve (B,V). Con numpy usa np.stack; con torch, torch.stack."""
    al, lz = _adelante(xp, e, T)
    be = _atras(xp, e, T)
    return xp.stack([xp.exp(al[j][1] + be[j][1] - lz) for j in range(e.shape[1])], 1)
