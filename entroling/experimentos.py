"""Etapa 5 (y 6): barrido de longitudes y órdenes; exactitud, matriz de
confusión y margen de decisión."""

from __future__ import annotations

import random

from .clasificador import Clasificador
from .huffman import bits_codificando


def fragmentos(texto: str, n: int, cantidad: int, rng: random.Random) -> list[str]:
    """Fragmentos aleatorios de n caracteres que empiezan al inicio de una palabra."""
    out = []
    limite = len(texto) - n - 1
    while len(out) < cantidad:
        i = rng.randint(0, limite)
        j = texto.find(" ", i)
        if j == -1 or j + 1 + n > len(texto):
            continue
        frag = texto[j + 1:j + 1 + n]
        if frag.strip():
            out.append(frag)
    return out


def evaluar(clasificador: Clasificador, textos_prueba: dict[str, str],
            longitudes: list[int], ordenes: list[int], por_clase: int,
            semilla: int = 2026, codigos_huffman: dict | None = None) -> dict:
    """Devuelve exactitud, matrices de confusión y margen promedio para cada
    combinación (n, k). Si se pasan códigos de Huffman, también evalúa la
    regla "práctica": elegir el código que produce menos bits."""
    clases = list(clasificador.modelos)
    idx = {c: i for i, c in enumerate(clases)}
    rng = random.Random(semilla)
    muestras = {n: {c: fragmentos(textos_prueba[c], n, por_clase, rng) for c in clases}
                for n in longitudes}

    resultados = []
    for n in longitudes:
        for k in ordenes:
            conf = [[0] * len(clases) for _ in clases]
            margenes = []
            for verdadera in clases:
                for frag in muestras[n][verdadera]:
                    h = clasificador.puntuar(frag, k)
                    orden = sorted(h.items(), key=lambda t: t[1])
                    conf[idx[verdadera]][idx[orden[0][0]]] += 1
                    margenes.append(orden[1][1] - orden[0][1])
            aciertos = sum(conf[i][i] for i in range(len(clases)))
            total = sum(map(sum, conf))
            resultados.append({"n": n, "k": k, "exactitud": aciertos / total,
                               "margen_promedio": sum(margenes) / len(margenes),
                               "confusion": conf})

    huff = []
    if codigos_huffman:
        for n in longitudes:
            aciertos = total = 0
            for verdadera in clases:
                for frag in muestras[n][verdadera]:
                    bits = {c: bits_codificando(frag, codigos_huffman[c]) for c in clases}
                    aciertos += min(bits, key=bits.get) == verdadera
                    total += 1
            huff.append({"n": n, "exactitud": aciertos / total})

    return {"clases": clases, "longitudes": longitudes, "ordenes": ordenes,
            "por_clase": por_clase, "resultados": resultados, "huffman": huff}
