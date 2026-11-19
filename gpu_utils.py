#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gpu_utils.py - Gestor de dispositivo (CUDA / CPU) y "backend" de arreglos con una sola API.

Objetivo: que los módulos de cómputo masivo (Monte Carlo, wheeling, VAE-PatchTST) escriban su lógica UNA vez y
corran igual sobre
  * PyTorch + CUDA (tu RTX 4060 Ti, float16 donde es seguro),
  * PyTorch en CPU,
  * NumPy puro (respaldo cuando PyTorch no está instalado; también lo usa la suite de pruebas rápida).

PyTorch se importa de forma perezosa: `import gpu_utils` NUNCA falla aunque torch no exista.
"""
import contextlib
import math

import numpy as np

try:                                   # PyTorch es opcional: sin él todo cae a NumPy
    import torch as _torch
except Exception:                      # pragma: no cover - depende del entorno
    _torch = None

_DTYPES_NP = {"f32": np.float32, "f16": np.float16, "i8": np.int8, "i16": np.int16, "i32": np.int32,
              "i64": np.int64, "u8": np.uint8, "bool": np.bool_}


def torch_disponible():
    return _torch is not None


def cuda_disponible():
    try:
        return _torch is not None and bool(_torch.cuda.is_available())
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------
# Backends (misma API; los algoritmos no saben si corren en NumPy o en torch)
# ----------------------------------------------------------------------------------------------
class BackendNP:
    nombre = "numpy"
    es_torch = False
    half = False
    device = "cpu"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(int(seed))

    # aleatoriedad
    def uniform(self, shape):
        return self.rng.random(shape, dtype=np.float32)

    def normal(self, shape):
        return self.rng.standard_normal(shape, dtype=np.float32)

    def randint(self, high, shape):
        return self.rng.integers(0, int(high), size=shape)

    def gamma(self, conc):
        return self.rng.gamma(np.asarray(conc, dtype=np.float64)).astype(np.float32)

    # construcción / conversión
    def zeros(self, shape, dtype="f32"):
        return np.zeros(shape, dtype=_DTYPES_NP[dtype])

    def asarray(self, a, dtype=None):
        a = np.asarray(a)
        return a.astype(_DTYPES_NP[dtype]) if dtype else a

    def to_numpy(self, x):
        return np.asarray(x)

    def arange(self, n):
        return np.arange(int(n))

    # operaciones
    def topk_idx(self, x, k):
        """Índices de los k mayores a lo largo del último eje (sin orden garantizado)."""
        return np.argpartition(-x, int(k) - 1, axis=-1)[..., :int(k)]

    def scatter_unos(self, idx, V, dtype="f32"):
        """idx:(...,k) -> máscara (...,V) con 1 en las posiciones de idx."""
        out = np.zeros(idx.shape[:-1] + (int(V),), dtype=_DTYPES_NP[dtype])
        np.put_along_axis(out, idx, 1, axis=-1)
        return out

    def matmul(self, a, b):
        return a @ b

    def max_last(self, x):
        return x.max(axis=-1)

    def sum(self, x, axis, dtype="f32"):
        return x.sum(axis=axis, dtype=_DTYPES_NP[dtype])

    def take(self, tabla, idx):
        return tabla[idx]

    def to_index(self, x):
        return np.asarray(x).astype(np.int64)

    def copy(self, x):
        return x.copy()

    def where(self, c, a, b):
        return np.where(c, a, b)

    def sync(self):
        return None


class BackendTorch:
    es_torch = True

    def __init__(self, device="cpu", seed=0, half=False):
        self.device = _torch.device(device)
        self.nombre = f"torch:{self.device.type}"
        self.half = bool(half) and self.device.type == "cuda"
        self.gen = _torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self._dt = {"f32": _torch.float32, "f16": _torch.float16, "i8": _torch.int8, "i16": _torch.int16,
                    "i32": _torch.int32, "i64": _torch.int64, "u8": _torch.uint8, "bool": _torch.bool}

    def uniform(self, shape):
        return _torch.rand(tuple(int(v) for v in np.atleast_1d(shape)), generator=self.gen, device=self.device, dtype=_torch.float32)

    def normal(self, shape):
        return _torch.randn(tuple(int(v) for v in np.atleast_1d(shape)), generator=self.gen, device=self.device, dtype=_torch.float32)

    def randint(self, high, shape):
        return _torch.randint(0, int(high), tuple(int(v) for v in np.atleast_1d(shape)), generator=self.gen,
                              device=self.device)

    def gamma(self, conc):
        c = _torch.as_tensor(conc, dtype=_torch.float32, device=self.device)
        # API pública; usa el RNG global del dispositivo (sembrado en GestorDispositivo.backend / fijar_semilla_global)
        return _torch.distributions.Gamma(c, _torch.ones_like(c)).sample()

    def zeros(self, shape, dtype="f32"):
        return _torch.zeros(tuple(int(v) for v in np.atleast_1d(shape)), dtype=self._dt[dtype], device=self.device)

    def asarray(self, a, dtype=None):
        t = _torch.as_tensor(np.asarray(a) if not _torch.is_tensor(a) else a, device=self.device)
        return t.to(self._dt[dtype]) if dtype else t

    def to_numpy(self, x):
        return x.detach().float().cpu().numpy() if _torch.is_tensor(x) and x.is_floating_point() \
            else (x.detach().cpu().numpy() if _torch.is_tensor(x) else np.asarray(x))

    def arange(self, n):
        return _torch.arange(int(n), device=self.device)

    def topk_idx(self, x, k):
        return _torch.topk(x, int(k), dim=-1).indices

    def scatter_unos(self, idx, V, dtype="f32"):
        out = _torch.zeros(tuple(idx.shape[:-1]) + (int(V),), dtype=self._dt[dtype], device=self.device)
        return out.scatter_(-1, idx, _torch.ones_like(idx, dtype=self._dt[dtype]))

    def matmul(self, a, b):
        return a @ b

    def max_last(self, x):
        return x.max(dim=-1).values

    def sum(self, x, axis, dtype="f32"):
        return x.sum(dim=axis, dtype=self._dt[dtype])

    def take(self, tabla, idx):
        return tabla[idx.long()]

    def to_index(self, x):
        return x.long()

    def copy(self, x):
        return x.clone()

    def where(self, c, a, b):
        return _torch.where(c, a, b)

    def sync(self):
        if self.device.type == "cuda":
            _torch.cuda.synchronize(self.device)


# ----------------------------------------------------------------------------------------------
# Gestor de dispositivo
# ----------------------------------------------------------------------------------------------
class GestorDispositivo:
    """
    preferir : 'auto' (cuda si existe, si no cpu), 'cuda', 'cpu' (torch en CPU) o 'numpy' (sin torch).
    precision: 'auto' (float16 con autocast si hay CUDA con capacidad >= 7.0, si no float32), 'float16', 'float32'.
    Si se pide cuda y no existe, cae a cpu y deja el motivo en `motivo_fallback` (nunca lanza).
    """

    def __init__(self, preferir="auto", precision="auto", seed=0, fraccion_vram=0.6):
        self.preferir = str(preferir)
        self.semilla = int(seed)
        self.fraccion_vram = float(fraccion_vram)
        self.motivo_fallback = ""
        self.torch_ok = _torch is not None and self.preferir != "numpy"
        if self.preferir == "numpy":
            self.motivo_fallback = "forzado por configuración (NumPy)"
        elif _torch is None:
            self.motivo_fallback = "PyTorch no instalado: se usa NumPy en CPU"
        self.usa_cuda = False
        if self.torch_ok and self.preferir in ("auto", "cuda"):
            if cuda_disponible():
                self.usa_cuda = True
            elif self.preferir == "cuda":
                self.motivo_fallback = "CUDA no disponible: se usa torch en CPU"
        self.dispositivo = "cuda" if self.usa_cuda else ("cpu" if self.torch_ok else "numpy")
        cap = (0, 0)
        if self.usa_cuda:
            try:
                cap = tuple(_torch.cuda.get_device_capability(0))
            except Exception:
                cap = (0, 0)
        self.capacidad = cap
        p = str(precision).lower()
        if p in ("float16", "fp16", "half") and self.usa_cuda:
            self.precision = "float16"
        elif p == "auto" and self.usa_cuda and cap >= (7, 0):
            self.precision = "float16"
        else:
            self.precision = "float32"
        if p in ("float16", "fp16", "half") and not self.usa_cuda:
            self.motivo_fallback = (self.motivo_fallback + "; " if self.motivo_fallback else "") + \
                "float16 solo con CUDA: se usa float32"
        self.fijar_semilla_global(self.semilla)

    # ---- semillas / contexto ----------------------------------------------------------------
    def fijar_semilla_global(self, seed):
        self.semilla = int(seed)
        np.random.seed(self.semilla % (2 ** 32))
        if self.torch_ok:
            _torch.manual_seed(self.semilla)
            if self.usa_cuda:
                _torch.cuda.manual_seed_all(self.semilla)

    def backend(self, seed=None):
        s = self.semilla if seed is None else int(seed)
        if not self.torch_ok:
            return BackendNP(s)
        _torch.manual_seed(s)
        return BackendTorch("cuda" if self.usa_cuda else "cpu", s, half=self.precision == "float16")

    @property
    def amp(self):
        return self.usa_cuda and self.precision == "float16"

    def autocast(self):
        """Contexto de precisión mixta (float16) en CUDA; contexto nulo en otro caso."""
        if self.amp:
            return _torch.autocast(device_type="cuda", dtype=_torch.float16)
        return contextlib.nullcontext()

    def device(self):
        return _torch.device("cuda" if self.usa_cuda else "cpu") if self.torch_ok else None

    # ---- memoria ----------------------------------------------------------------------------
    def vram(self):
        """(libre_GB, total_GB, usada_por_torch_GB); ceros sin CUDA."""
        if not self.usa_cuda:
            return 0.0, 0.0, 0.0
        try:
            libre, total = _torch.cuda.mem_get_info()
            usada = _torch.cuda.memory_allocated() / 2 ** 30
            return libre / 2 ** 30, total / 2 ** 30, usada
        except Exception:
            return 0.0, 0.0, 0.0

    def lote_para_vram(self, bytes_por_muestra, max_lote=65536, min_lote=64, tope_cpu=4096):
        """Tamaño de lote que cabe en `fraccion_vram` de la VRAM libre (o tope_cpu en CPU)."""
        bps = max(1.0, float(bytes_por_muestra))
        if not self.usa_cuda:
            return int(max(min_lote, min(tope_cpu, max_lote)))
        libre = self.vram()[0] * 2 ** 30
        return int(max(min_lote, min(max_lote, libre * self.fraccion_vram / bps)))

    def liberar(self):
        if self.usa_cuda:
            try:
                _torch.cuda.empty_cache()
            except Exception:
                pass

    # ---- información para la UI / manifest ----------------------------------------------------
    def info(self):
        libre, total, usada = self.vram()
        nombre = ""
        if self.usa_cuda:
            try:
                nombre = _torch.cuda.get_device_name(0)
            except Exception:
                nombre = "CUDA"
        return {"torch_instalado": _torch is not None,
                "torch_version": getattr(_torch, "__version__", ""),
                "cuda_version": getattr(getattr(_torch, "version", None), "cuda", "") or "",
                "cuda_disponible": cuda_disponible(),
                "dispositivo": self.dispositivo, "gpu": nombre or "—",
                "capacidad": f"{self.capacidad[0]}.{self.capacidad[1]}" if self.usa_cuda else "—",
                "vram_total_gb": round(total, 2), "vram_libre_gb": round(libre, 2),
                "vram_usada_torch_gb": round(usada, 2), "precision": self.precision,
                "backend": self.backend(self.semilla).nombre, "motivo_fallback": self.motivo_fallback}


_CACHE = {}


def obtener_gestor(cfg=None, seed=0):
    """Gestor cacheado por (preferir, precision, seed) a partir de la sección `gpu_y_avanzado` de la config."""
    g = (cfg or {}).get("gpu_y_avanzado", cfg) or {}
    clave = (str(g.get("dispositivo", "auto")), str(g.get("precision", "auto")), int(seed),
             float(g.get("fraccion_vram", 0.6)))
    if clave not in _CACHE:
        _CACHE[clave] = GestorDispositivo(clave[0], clave[1], clave[2], clave[3])
    return _CACHE[clave]


def info_gpu():
    """Resumen rápido del estado de la GPU (para la barra lateral de la UI). Nunca lanza."""
    try:
        return GestorDispositivo("auto").info()
    except Exception as e:                                   # pragma: no cover
        return {"torch_instalado": _torch is not None, "cuda_disponible": False, "dispositivo": "cpu",
                "gpu": "—", "vram_total_gb": 0.0, "vram_libre_gb": 0.0, "vram_usada_torch_gb": 0.0,
                "precision": "float32", "backend": "numpy", "motivo_fallback": f"error: {e}"}


def gumbel_topk_mascara(be, logw, n, M, V):
    """
    M sorteos de n números SIN reemplazo con probabilidades de inclusión secuencial ∝ exp(logw) (truco de
    Gumbel-top-k; con logw constante es exactamente el sorteo uniforme de n de V). Devuelve (M,V) {0,1} uint8.
    """
    u = be.uniform((int(M), int(V)))
    g = -_log(-_log(u * (1 - 1e-7) + 1e-12))
    lw = be.asarray(np.asarray(logw, dtype=np.float32))
    return be.scatter_unos(be.topk_idx(g + lw, n), V, "u8")


def _log(x):
    return _torch.log(x) if (_torch is not None and _torch.is_tensor(x)) else np.log(x)


def logsumexp_np(a, axis=None):
    a = np.asarray(a, float)
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis)


def tabla_pesos_nivel(n, pesos):
    """Vector (n+1,) con el valor acumulado de tener h aciertos: sum_{t<=h} w_t. `pesos` {t: w_t}."""
    v = np.zeros(int(n) + 1, dtype=np.float32)
    for h in range(int(n) + 1):
        v[h] = float(sum(w for t, w in pesos.items() if int(t) <= h))
    return v


def log2_seguro(x):
    return math.log(x, 2) if x > 0 else float("-inf")
