"""Medidas de teoría de la información (Capítulo 2 del preinforme)."""

from __future__ import annotations

import math
from collections import Counter

from .modelo import ModeloNGramas
from .preproceso import ALFABETO, M

H0 = math.log2(M)  # entropía de orden cero (máxima): log2 27 ≈ 4.755 bits


def informacion_propia(p: float) -> float:
    """Ecuación (2.1): I(x) = -log2 p(x)."""
    return -math.log2(p) if p > 0 else float("inf")


def entropia(dist) -> float:
    """Ecuación (2.2). Acepta un dict de probabilidades o un Counter de conteos."""
    valores = list(dist.values())
    total = sum(valores)
    h = 0.0
    for v in valores:
        if v > 0:
            p = v / total
            h -= p * math.log2(p)
    return h


def entropia_texto(texto: str) -> float:
    """Entropía empírica de orden 1 de un texto (ejemplo de la Tabla 2.1)."""
    return entropia(Counter(texto))


def entropia_condicional(modelo: ModeloNGramas, k: int) -> float:
    """Ecuación (2.8): F_k = H(X_n | X_{n-k} ... X_{n-1}), estimada por
    máxima verosimilitud (frecuencias relativas, sin suavizar)."""
    gramas = modelo.ngramas[k]
    ctx = modelo.contextos[k]
    total = sum(gramas.values())
    h = 0.0
    for g, c in gramas.items():
        p_sx = c / total
        p_x_dado_s = c / ctx[g[:-1]]
        h -= p_sx * math.log2(p_x_dado_s)
    return h


def redundancia(h: float, m: int = M) -> float:
    """Ecuación (2.10): R = 1 - H / log2 M."""
    return 1.0 - h / math.log2(m)


def divergencia_kl(p: dict, q: dict) -> float:
    """Ecuación (2.13): D(p || q) en bits."""
    d = 0.0
    for x, px in p.items():
        if px > 0:
            qx = q.get(x, 0.0)
            if qx <= 0:
                return float("inf")
            d += px * math.log2(px / qx)
    return d


def entropia_cruzada_dist(p: dict, q: dict) -> float:
    """Ecuación (2.14): H(p, q) = H(p) + D(p || q)."""
    h = 0.0
    for x, px in p.items():
        if px > 0:
            h -= px * math.log2(q[x])
    return h


def informacion_mutua_consecutivas(modelo: ModeloNGramas) -> float:
    """Ecuación (2.6): I(X_{n-1}; X_n) = H(X_n) - H(X_n | X_{n-1}) = F0 - F1."""
    return entropia_condicional(modelo, 0) - entropia_condicional(modelo, 1)


def medidas_fuente(modelo: ModeloNGramas) -> dict:
    """Resumen de la Etapa 3 para un idioma/autor."""
    F = [entropia_condicional(modelo, k) for k in range(modelo.orden_max + 1)]
    return {
        "H0": H0,
        "F": F,
        "redundancia": [redundancia(f) for f in F],
        "info_mutua": F[0] - F[1] if len(F) > 1 else None,
        "n_caracteres": modelo.n_caracteres,
    }


def matriz_divergencias(modelos: dict[str, ModeloNGramas]) -> dict:
    """D(p_i || p_j) entre las distribuciones de unigramas (suavizadas)."""
    nombres = list(modelos)
    dists = {n: modelos[n].distribucion_unigramas() for n in nombres}
    return {
        "nombres": nombres,
        "D": [[divergencia_kl(dists[i], dists[j]) for j in nombres] for i in nombres],
    }


def matriz_bigramas(modelo: ModeloNGramas) -> list[list[float]]:
    """p(x | s) para s, x en el alfabeto (27 x 27), estimada con suavizado."""
    return [[modelo.prob(s, x) for x in ALFABETO] for s in ALFABETO]
