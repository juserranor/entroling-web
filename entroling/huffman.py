"""Sección 2.8: código de Huffman por idioma, longitud media y eficiencia."""

from __future__ import annotations

import heapq
import itertools
import math


def construir_huffman(dist: dict[str, float]) -> dict:
    """Construye un código de Huffman binario para la distribución dada.

    Devuelve el código {símbolo: palabra}, el árbol (anidado, para dibujarlo),
    la longitud media L, la entropía H y la eficiencia eta = H / L."""
    contador = itertools.count()  # desempate determinista
    heap = [(p, next(contador), {"s": s, "p": p}) for s, p in sorted(dist.items()) if p > 0]
    heapq.heapify(heap)
    if len(heap) == 1:
        p, _, nodo = heap[0]
        arbol = {"p": p, "hijos": [nodo]}
    else:
        while len(heap) > 1:
            p1, _, n1 = heapq.heappop(heap)
            p2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (p1 + p2, next(contador), {"p": p1 + p2, "hijos": [n2, n1]}))
        arbol = heap[0][2]

    codigo: dict[str, str] = {}

    def recorrer(nodo, prefijo):
        if "s" in nodo:
            codigo[nodo["s"]] = prefijo or "0"
            return
        for bit, hijo in zip("01", nodo["hijos"]):
            recorrer(hijo, prefijo + bit)

    recorrer(arbol, "")
    L = sum(dist[s] * len(c) for s, c in codigo.items())
    H = -sum(p * math.log2(p) for p in dist.values() if p > 0)
    return {"codigo": codigo, "arbol": arbol, "L": L, "H": H, "eficiencia": H / L}


def bits_codificando(texto: str, codigo: dict[str, str]) -> int:
    """Número de bits al codificar el texto con un código dado.
    Versión "práctica" de la regla de decisión (2.16)."""
    return sum(len(codigo[c]) for c in texto)
