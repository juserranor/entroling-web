"""Etapa 1: construcción del corpus a partir de Project Gutenberg.

Cada obra se descarga primero del sitio oficial de Project Gutenberg y, si no
está disponible, del espejo GITenberg en GitHub. La partición
entrenamiento/prueba se hace por obras distintas para evitar sobreajuste.

Uso:  python -m entroling.corpus        (descarga a data/raw/)
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from .preproceso import preprocesar, quitar_licencia_gutenberg

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
DIR_PROC = RAIZ / "data" / "procesado"

IDIOMAS = {"es": "Español", "en": "Inglés", "pt": "Portugués", "fr": "Francés", "de": "Alemán"}

# id Gutenberg, título, autor, idioma, partición, repositorio GITenberg (espejo), archivo
CATALOGO = [
    # ----- Español (también corpus de autoría) -----
    (2000, "Don Quijote", "Cervantes", "es", "train", "Don-Quijote_2000", "2000-8.txt"),
    (15115, "Novelas y teatro", "Cervantes", "es", "train", "Novelas-y-teatro_15115", "15115-8.txt"),
    (61202, "Novelas ejemplares", "Cervantes", "es", "test", "Novelas-ejemplares_61202", "61202-0.txt"),
    (21831, "Misericordia", "Galdós", "es", "train", "Misericordia_21831", "21831-8.txt"),
    (67189, "El 19 de marzo y el 2 de mayo", "Galdós", "es", "train", "El-19-de-marzo-y-el-2-de-mayo_67189", "67189-0.txt"),
    (71614, "Los cien mil hijos de San Luis", "Galdós", "es", "train", "Los-cien-mil-hijos-de-San-Luis_71614", "71614-0.txt"),
    (67415, "Gerona", "Galdós", "es", "test", "Gerona_67415", "67415-0.txt"),
    (33474, "La horda", "Blasco Ibáñez", "es", "train", "La-horda_33474", "33474-8.txt"),
    (57781, "Cañas y barro", "Blasco Ibáñez", "es", "train", "Canas-y-barro-Novela_57781", "57781-0.txt"),
    (14944, "La barraca", "Blasco Ibáñez", "es", "test", "La-Barraca_14944", "14944-8.txt"),
    (18005, "Los pazos de Ulloa", "Pardo Bazán", "es", "train", "Los-pazos-de-Ulloa_18005", "18005-8.txt"),
    (52597, "Insolación y Morriña", "Pardo Bazán", "es", "train", "Insolacion-y-Morrina-Dos-historias-amorosas_52597", "52597-0.txt"),
    (56044, "Dulce dueño", "Pardo Bazán", "es", "train", "Dulce-Dueno_56044", "56044-0.txt"),
    (55514, "Cuentos de amor", "Pardo Bazán", "es", "test", "Cuentos-de-amor_55514", "55514-0.txt"),
    (53552, "Obras escogidas", "Bécquer", "es", "train", "Obras-escogidas_53552", "53552-8.txt"),
    # ----- Inglés -----
    (1342, "Pride and Prejudice", "Austen", "en", "train", "Pride-and-Prejudice_1342", "1342.txt"),
    (2701, "Moby Dick", "Melville", "en", "train", "Moby-Dick--Or-The-Whale_2701", "2701.txt"),
    (76, "Adventures of Huckleberry Finn", "Twain", "en", "train", "Adventures-of-Huckleberry-Finn_76", "76.txt"),
    (11, "Alice's Adventures in Wonderland", "Carroll", "en", "train", "Alice-s-Adventures-in-Wonderland_11", "11.txt"),
    (98, "A Tale of Two Cities", "Dickens", "en", "test", "A-Tale-of-Two-Cities_98", "98.txt"),
    # ----- Francés -----
    (14155, "Madame Bovary", "Flaubert", "fr", "train", "Madame-Bovary_14155", "14155-8.txt"),
    (17989, "Le comte de Monte-Cristo I", "Dumas", "fr", "train", "Le-comte-de-Monte-Cristo-Tome-I_17989", "17989-8.txt"),
    (5711, "Germinal", "Zola", "fr", "train", "Germinal_5711", "5711-8.txt"),
    (4650, "Candide", "Voltaire", "fr", "train", "Candide_4650", "4650-8.txt"),
    (19657, "Notre-Dame de Paris", "Hugo", "fr", "train", "Notre-Dame-de-Paris_19657", "19657-8.txt"),
    (800, "Le tour du monde en 80 jours", "Verne", "fr", "test", "Le-Tour-du-monde-en-quatre-vingts-jours_800", "800-8.txt"),
    # ----- Alemán -----
    (5323, "Effi Briest", "Fontane", "de", "train", "Effi-Briest_5323", "5323-8.txt"),
    (53628, "Der Stechlin", "Fontane", "de", "train", "Der-Stechlin-Roman_53628", "53628-0.txt"),
    (22367, "Die Verwandlung", "Kafka", "de", "train", "Die-Verwandlung_22367", "22367-8.txt"),
    (17362, "Der goldene Topf", "Hoffmann", "de", "train", "Der-Goldene-Topf_17362", "17362-8.txt"),
    (74008, "Der Schimmelreiter", "Storm", "de", "test", "Der-Schimmelreiter_74008", "74008-0.txt"),
    # ----- Portugués -----
    (18220, "A Cidade e as Serras", "Eça de Queirós", "pt", "train", "A-Cidade-e-as-Serras_18220", "18220-8.txt"),
    (54829, "Memórias Póstumas de Brás Cubas", "Machado de Assis", "pt", "train", "Memorias-Posthumas-de-Braz-Cubas_54829", "54829-8.txt"),
    (55682, "Quincas Borba", "Machado de Assis", "pt", "train", "Quincas-Borba_55682", "55682-8.txt"),
    (55752, "Dom Casmurro", "Machado de Assis", "pt", "test", "Dom-Casmurro_55752", "55752-8.txt"),
]

AUTORES = ["Cervantes", "Galdós", "Blasco Ibáñez", "Pardo Bazán"]


def _urls(libro) -> list[str]:
    gid, *_, repo, archivo = libro
    return [
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://raw.githubusercontent.com/GITenberg/{repo}/master/{archivo}",
    ]


def _decodificar(datos: bytes) -> str:
    try:
        return datos.decode("utf-8-sig")
    except UnicodeDecodeError:
        return datos.decode("latin-1")


def descargar(forzar: bool = False) -> None:
    DIR_RAW.mkdir(parents=True, exist_ok=True)
    for libro in CATALOGO:
        gid, titulo = libro[0], libro[1]
        destino = DIR_RAW / f"{gid}.txt"
        if destino.exists() and not forzar:
            continue
        for url in _urls(libro):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    texto = _decodificar(r.read())
                destino.write_text(texto, encoding="utf-8")
                print(f"  ✓ {gid:>6}  {titulo}  ({url.split('/')[2]})")
                break
            except Exception as e:  # noqa: BLE001
                print(f"  · {gid:>6}  falló {url.split('/')[2]}: {e}", file=sys.stderr)
        else:
            raise RuntimeError(f"No se pudo descargar el libro {gid} ({titulo}).")


def texto_procesado(gid: int) -> str:
    """Texto de una obra limpio y normalizado (con caché en data/procesado)."""
    DIR_PROC.mkdir(parents=True, exist_ok=True)
    cache = DIR_PROC / f"{gid}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    bruto = (DIR_RAW / f"{gid}.txt").read_text(encoding="utf-8")
    t = preprocesar(quitar_licencia_gutenberg(bruto))
    cache.write_text(t, encoding="utf-8")
    return t


def corpus_por(clave: str, particion: str) -> dict[str, list[str]]:
    """Agrupa textos procesados por idioma ('idioma') o autor ('autor')."""
    out: dict[str, list[str]] = {}
    for gid, _t, autor, idioma, part, *_ in CATALOGO:
        if part != particion:
            continue
        if clave == "idioma":
            out.setdefault(idioma, []).append(texto_procesado(gid))
        elif clave == "autor" and autor in AUTORES:
            out.setdefault(autor, []).append(texto_procesado(gid))
    return out


def resumen_catalogo() -> list[dict]:
    filas = []
    for gid, titulo, autor, idioma, part, *_ in CATALOGO:
        filas.append({"id": gid, "titulo": titulo, "autor": autor, "idioma": idioma,
                      "particion": part, "caracteres": len(texto_procesado(gid))})
    return filas


if __name__ == "__main__":
    descargar(forzar="--forzar" in sys.argv)
    print(json.dumps(resumen_catalogo(), ensure_ascii=False, indent=1))
