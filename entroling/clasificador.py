"""Etapa 4: clasificador por mínima entropía cruzada (Algoritmo 1, regla 2.16)."""

from __future__ import annotations

import math

from .modelo import ModeloNGramas
from .preproceso import preprocesar


class Clasificador:
    def __init__(self, modelos: dict[str, ModeloNGramas]):
        self.modelos = modelos

    def puntuar(self, texto_pre: str, k: int) -> dict[str, float]:
        """Entropía cruzada H(x; M_j) en bits/símbolo para cada modelo."""
        return {n: m.entropia_cruzada(texto_pre, k) for n, m in self.modelos.items()}

    def clasificar(self, texto: str, k: int = 2, ya_preprocesado: bool = False) -> dict:
        x = texto if ya_preprocesado else preprocesar(texto)
        if not x:
            raise ValueError("El texto no contiene letras del alfabeto.")
        h = self.puntuar(x, k)
        ranking = sorted(h.items(), key=lambda t: t[1])
        ganador, h1 = ranking[0]
        margen = ranking[1][1] - h1 if len(ranking) > 1 else float("inf")
        # Probabilidad a posteriori con priors uniformes: P(L|x) ∝ 2^{-n·H}
        n = len(x) - min(k, len(x) - 1)
        logs = {nom: -n * hv * math.log(2) for nom, hv in h.items()}
        mx = max(logs.values())
        z = sum(math.exp(v - mx) for v in logs.values())
        posterior = {nom: math.exp(v - mx) / z for nom, v in logs.items()}
        return {
            "prediccion": ganador,
            "entropias": h,
            "ranking": ranking,
            "margen_bits": margen,
            "posterior": posterior,
            "n": len(x),
            "texto_preprocesado": x,
        }
