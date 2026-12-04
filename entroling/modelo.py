"""Etapa 3: modelo de n-gramas de caracteres con suavizado aditivo.

Un modelo de orden k (fuente de Markov de orden k) equivale a un modelo de
(k+1)-gramas:  p(x | s) con |s| = k.  Ecuación (2.12) del preinforme:

    p_alpha(x | s) = (c(sx) + alpha) / (c(s) + alpha * M)
"""

from __future__ import annotations

import math
from collections import Counter

from .preproceso import ALFABETO, M


class ModeloNGramas:
    """Cuenta n-gramas de orden 0..orden_max y entrega probabilidades
    condicionales suavizadas."""

    def __init__(self, orden_max: int = 3, alpha: float = 0.5, nombre: str = ""):
        if not 0 < alpha <= 1:
            raise ValueError("alpha debe estar en (0, 1]")
        self.orden_max = orden_max
        self.alpha = alpha
        self.nombre = nombre
        # ngramas[k] = Counter de (k+1)-gramas ; contextos[k] = Counter de k-gramas
        self.ngramas: list[Counter] = [Counter() for _ in range(orden_max + 1)]
        self.contextos: list[Counter] = [Counter() for _ in range(orden_max + 1)]
        self.n_caracteres = 0
        self._cache_log: list[dict] = [dict() for _ in range(orden_max + 1)]

    # ------------------------------------------------------------------ entrenamiento
    def entrenar(self, texto: str) -> "ModeloNGramas":
        """Acumula los conteos de un texto ya preprocesado."""
        n = len(texto)
        self.n_caracteres += n
        for k in range(self.orden_max + 1):
            g = k + 1
            cnt = self.ngramas[k]
            for i in range(n - g + 1):
                cnt[texto[i:i + g]] += 1
        self._recalcular_contextos()
        return self

    def _recalcular_contextos(self) -> None:
        # c(s) = sum_x c(sx): número de veces que s aparece seguido de algún símbolo
        for k in range(self.orden_max + 1):
            ctx = Counter()
            for gram, c in self.ngramas[k].items():
                ctx[gram[:-1]] += c
            self.contextos[k] = ctx
        self._cache_log = [dict() for _ in range(self.orden_max + 1)]

    # ------------------------------------------------------------------ probabilidades
    def prob(self, contexto: str, x: str) -> float:
        """p_alpha(x | contexto); el orden es len(contexto)."""
        k = len(contexto)
        num = self.ngramas[k][contexto + x] + self.alpha
        den = self.contextos[k][contexto] + self.alpha * M
        return num / den

    def log2_prob(self, contexto: str, x: str) -> float:
        k = len(contexto)
        clave = contexto + x
        cache = self._cache_log[k]
        v = cache.get(clave)
        if v is None:
            v = math.log2(self.prob(contexto, x))
            cache[clave] = v
        return v

    def distribucion_unigramas(self, suavizada: bool = True) -> dict[str, float]:
        """p(x) para cada símbolo del alfabeto."""
        if suavizada:
            return {a: self.prob("", a) for a in ALFABETO}
        total = sum(self.ngramas[0].values())
        return {a: self.ngramas[0][a] / total for a in ALFABETO}

    # ------------------------------------------------------------------ entropía cruzada
    def entropia_cruzada(self, texto: str, k: int) -> float:
        """Ecuación (2.15): bits promedio por símbolo que el modelo de orden k
        necesita para describir el texto (Algoritmo 1)."""
        k = min(k, self.orden_max, max(len(texto) - 1, 0))
        n = len(texto)
        if n == 0:
            return float("nan")
        bits = 0.0
        for i in range(k, n):
            bits -= self.log2_prob(texto[i - k:i], texto[i])
        return bits / (n - k)

    # ------------------------------------------------------------------ exportación
    def a_dict(self, orden_export: int | None = None) -> dict:
        """Representación compacta para la web (solo conteos de n-gramas;
        los contextos se reconstruyen sumando)."""
        orden_export = self.orden_max if orden_export is None else orden_export
        return {
            "nombre": self.nombre,
            "alpha": self.alpha,
            "orden_max": orden_export,
            "n_caracteres": self.n_caracteres,
            "ngramas": [dict(self.ngramas[k]) for k in range(orden_export + 1)],
        }
