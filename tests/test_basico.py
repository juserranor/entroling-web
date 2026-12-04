"""Pruebas básicas:  python -m pytest -q   (o  python tests/test_basico.py)"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entroling.clasificador import Clasificador  # noqa: E402
from entroling.huffman import construir_huffman  # noqa: E402
from entroling.medidas import (divergencia_kl, entropia, entropia_condicional,  # noqa: E402
                               entropia_texto)
from entroling.modelo import ModeloNGramas  # noqa: E402
from entroling.preproceso import preprocesar  # noqa: E402


def test_preproceso():
    assert preprocesar("¡Canción, PINGÜINO y Straße!  Œuvre — çà") == "cancion pinguino y strasse oeuvre ca"


def test_tabla_2_1():
    # Ejemplo del preinforme: H = 3,514 bits/símbolo
    assert abs(entropia_texto("la teoria de la informacion") - 3.514) < 1e-3


def test_entropia_limites():
    assert entropia({"a": 1.0}) == 0
    assert abs(entropia({c: 1 / 27 for c in "abcdefghijklmnopqrstuvwxyz "}) - math.log2(27)) < 1e-12


def test_gibbs():
    p, q = {"a": .7, "b": .3}, {"a": .4, "b": .6}
    assert divergencia_kl(p, q) > 0 and divergencia_kl(p, p) == 0
    assert divergencia_kl(p, q) != divergencia_kl(q, p)  # asimetría


def test_huffman_cota():
    dist = {"a": .4, "b": .2, "c": .2, "d": .1, "e": .1}
    h = construir_huffman(dist)
    assert h["H"] <= h["L"] < h["H"] + 1
    assert abs(h["L"] - 2.2) < 1e-12


def test_probabilidades_suman_uno():
    m = ModeloNGramas(2, 0.5).entrenar("el perro y el gato de la casa")
    for ctx in ["", "e", "el"]:
        s = sum(m.prob(ctx, x) for x in "abcdefghijklmnopqrstuvwxyz ")
        assert abs(s - 1) < 1e-12


def test_condicional_no_creciente():
    t = preprocesar("En un lugar de la Mancha, de cuyo nombre no quiero acordarme, " * 20)
    m = ModeloNGramas(2, 0.5).entrenar(t)
    f = [entropia_condicional(m, k) for k in range(3)]
    assert f[0] >= f[1] >= f[2]


def test_clasificador_juguete():
    es = ModeloNGramas(2, .5, "es").entrenar(preprocesar("el perro come la comida que le dan en la casa " * 30))
    en = ModeloNGramas(2, .5, "en").entrenar(preprocesar("the dog eats the food that they give him at home " * 30))
    r = Clasificador({"es": es, "en": en}).clasificar("La casa del perro", k=2)
    assert r["prediccion"] == "es" and r["margen_bits"] > 0


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("✓", nombre)
