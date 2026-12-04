"""Pipeline completo de EntroLing.

    python entrenar.py              # todo: corpus, medidas, experimentos y exportación
    python entrenar.py --rapido     # menos fragmentos de prueba (para probar)

Genera:
  resultados/*.csv, resultados/*.png  — tablas y figuras para el informe
  web/data/*.json                     — modelos y resultados que usa la página web
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

from entroling import corpus
from entroling.clasificador import Clasificador
from entroling.exportar_web import guardar
from entroling.huffman import construir_huffman
from entroling.medidas import (H0, matriz_bigramas, matriz_divergencias,
                               medidas_fuente)
from entroling.modelo import ModeloNGramas
from entroling.experimentos import evaluar
from entroling.preproceso import ALFABETO

RAIZ = Path(__file__).resolve().parent
DIR_RES = RAIZ / "resultados"
ORDEN_MAX = 3      # k = 0..3  (unigramas a tetragramas)
ALPHA = 0.5


def entrenar_modelos(grupos: dict[str, list[str]], nombres: dict[str, str] | None = None):
    modelos = {}
    for clave, textos in grupos.items():
        m = ModeloNGramas(ORDEN_MAX, ALPHA, nombre=(nombres or {}).get(clave, clave))
        for t in textos:
            # Se separan las obras con un espacio para no crear n-gramas espurios
            m.entrenar(" " + t)
        modelos[clave] = m
    return modelos


def escribir_csv(nombre: str, filas: list[dict]) -> None:
    DIR_RES.mkdir(exist_ok=True)
    with open(DIR_RES / nombre, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def fuentes_info(modelos: dict[str, ModeloNGramas]) -> dict:
    info = {}
    for clave, m in modelos.items():
        uni = m.distribucion_unigramas(suavizada=False)
        uni = {a: (p if p > 0 else 1e-9) for a, p in uni.items()}
        huff = construir_huffman(uni)
        info[clave] = {
            "nombre": m.nombre,
            "medidas": medidas_fuente(m),
            "unigramas": [uni[a] for a in ALFABETO],
            "bigramas": matriz_bigramas(m),
            "huffman": {"codigo": huff["codigo"], "L": huff["L"], "H": huff["H"],
                        "eficiencia": huff["eficiencia"]},
        }
    return info


def figuras(exp_idioma: dict, exp_autor: dict, fuentes: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib no instalado: se omiten las figuras)")
        return
    # Paleta Nebula (misma que la web)
    plt.rcParams.update({
        "figure.facecolor": "#FFF8F4", "axes.facecolor": "#FFF8F4",
        "axes.edgecolor": "#DFB6B2", "axes.labelcolor": "#522B5B",
        "xtick.color": "#854F6C", "ytick.color": "#854F6C",
        "text.color": "#190019", "grid.color": "#DFB6B2",
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    })
    colores = ["#DFB6B2", "#854F6C", "#522B5B", "#2B124C"]
    for exp, nombre, titulo in [(exp_idioma, "exactitud_idioma.png", "Identificación de idioma"),
                                (exp_autor, "exactitud_autor.png", "Atribución de autoría")]:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for k, c in zip(exp["ordenes"], colores):
            ys = [r["exactitud"] * 100 for r in exp["resultados"] if r["k"] == k]
            ax.plot(exp["longitudes"], ys, "o-", color=c, label=f"orden k={k}")
        ax.set_xscale("log")
        ax.set_xticks(exp["longitudes"], [str(n) for n in exp["longitudes"]])
        ax.minorticks_off()
        ax.set_xlabel("longitud del texto n [caracteres]")
        ax.set_ylabel("exactitud [%]")
        ax.set_title(titulo)
        ax.grid(alpha=.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(DIR_RES / nombre, dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (clave, f), c in zip(fuentes.items(), ["#190019", "#2B124C", "#522B5B", "#854F6C", "#C08A8E"]):
        F = f["medidas"]["F"]
        ax.plot(range(-1, len(F)), [H0] + F, "o-", label=f["nombre"], color=c)
    ax.set_xticks(range(-1, ORDEN_MAX + 1), ["H0"] + [f"F{k}" for k in range(ORDEN_MAX + 1)])
    ax.set_ylabel("bits / símbolo")
    ax.set_title("Entropía condicional por orden")
    ax.grid(alpha=.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIR_RES / "entropias_por_orden.png", dpi=150)
    plt.close(fig)


def _fragmento_legible(gid: int, posicion: float = 0.4, largo: int = 600) -> str:
    """Párrafo de una obra de prueba (con tildes y puntuación) para la web."""
    from entroling.preproceso import quitar_licencia_gutenberg
    t = quitar_licencia_gutenberg((corpus.DIR_RAW / f"{gid}.txt").read_text(encoding="utf-8"))
    t = t.replace("\r\n", "\n")
    i = t.find("\n\n", int(len(t) * posicion))
    trozo = " ".join(t[i:i + largo * 2].split())
    trozo = trozo.replace("_", "")
    fin = max(trozo.rfind(". ", 0, largo), trozo.rfind("? ", 0, largo), trozo.rfind("! ", 0, largo))
    return trozo[:fin + 1] if fin > 100 else trozo[:largo]


def ejemplos() -> dict:
    """Ejemplos tomados de las obras de PRUEBA (no vistas en el entrenamiento)."""
    out = {"idioma": [], "autor": []}
    for gid, titulo, autor, idioma, part, *_ in corpus.CATALOGO:
        if part != "test":
            continue
        base = {"titulo": titulo, "autor": autor, "idioma": idioma}
        if autor in corpus.AUTORES:  # la autoría necesita textos largos
            out["autor"].append({**base, "texto": _fragmento_legible(gid, 0.5, 3000)})
        if idioma != "es" or titulo == "La barraca":
            out["idioma"].append({**base, "texto": _fragmento_legible(gid)})
    return out


def main(rapido: bool = False) -> None:
    t0 = time.time()
    print("1) Corpus")
    corpus.descargar()
    catalogo = corpus.resumen_catalogo()

    print("2) Modelos de idioma")
    idiomas = entrenar_modelos(corpus.corpus_por("idioma", "train"), corpus.IDIOMAS)
    print("3) Modelos de autor")
    autores = entrenar_modelos(corpus.corpus_por("autor", "train"))

    print("4) Medidas de las fuentes")
    f_idi = fuentes_info(idiomas)
    f_aut = fuentes_info(autores)
    kl_idi = matriz_divergencias(idiomas)
    kl_aut = matriz_divergencias(autores)

    filas = []
    for clave, f in f_idi.items():
        med = f["medidas"]
        fila = {"idioma": f["nombre"], "caracteres": med["n_caracteres"], "H0": round(H0, 4)}
        for k, v in enumerate(med["F"]):
            fila[f"F{k}"] = round(v, 4)
        fila["R(F3)"] = round(med["redundancia"][-1], 4)
        fila["I(Xn-1;Xn)"] = round(med["info_mutua"], 4)
        fila["Huffman_L"] = round(f["huffman"]["L"], 4)
        fila["eficiencia"] = round(f["huffman"]["eficiencia"], 4)
        filas.append(fila)
    escribir_csv("entropias_idiomas.csv", filas)

    print("5) Experimentos de idioma")
    prueba_idi = {k: " ".join(v) for k, v in corpus.corpus_por("idioma", "test").items()}
    exp_idi = evaluar(Clasificador(idiomas), prueba_idi,
                      longitudes=[10, 20, 50, 100, 200, 500], ordenes=list(range(ORDEN_MAX + 1)),
                      por_clase=60 if rapido else 300,
                      codigos_huffman={c: f_idi[c]["huffman"]["codigo"] for c in idiomas})
    print("6) Experimentos de autoría")
    prueba_aut = {k: " ".join(v) for k, v in corpus.corpus_por("autor", "test").items()}
    exp_aut = evaluar(Clasificador(autores), prueba_aut,
                      longitudes=[100, 200, 500, 1000, 2000, 5000], ordenes=list(range(ORDEN_MAX + 1)),
                      por_clase=30 if rapido else 120)
    for nombre, exp in [("exactitud_idioma.csv", exp_idi), ("exactitud_autor.csv", exp_aut)]:
        escribir_csv(nombre, [{"n": r["n"], "k": r["k"], "exactitud": round(r["exactitud"], 4),
                               "margen_bits": round(r["margen_promedio"], 4)} for r in exp["resultados"]])

    print("7) Figuras")
    figuras(exp_idi, exp_aut, f_idi)

    print("8) Exportación para la web")
    guardar("modelos_idioma.json", {c: m.a_dict() for c, m in idiomas.items()})
    guardar("modelos_autor.json", {c: m.a_dict() for c, m in autores.items()})
    guardar("fuentes.json", {
        "alfabeto": ALFABETO, "H0": H0, "alpha": ALPHA, "orden_max": ORDEN_MAX,
        "idiomas": f_idi, "autores": f_aut,
        "kl_idiomas": kl_idi, "kl_autores": kl_aut,
        "catalogo": catalogo,
    }, dec=5)
    guardar("experimentos.json", {"idioma": exp_idi, "autor": exp_aut,
                                  "nombres_idioma": corpus.IDIOMAS})

    guardar("ejemplos.json", ejemplos())

    print(f"Listo en {time.time() - t0:.0f} s")
    for f in filas:
        print("  ", f)
    for exp, et in [(exp_idi, "idioma"), (exp_aut, "autor")]:
        print(f"   Exactitud {et} (k = {ORDEN_MAX - 1}):",
              {r["n"]: round(r["exactitud"] * 100, 1) for r in exp["resultados"] if r["k"] == ORDEN_MAX - 1})


if __name__ == "__main__":
    main(rapido="--rapido" in sys.argv)
