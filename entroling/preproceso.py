"""Etapa 2: normalización del texto al alfabeto de 27 símbolos (a-z + espacio)."""

import re
import unicodedata

ALFABETO = "abcdefghijklmnopqrstuvwxyz "
M = len(ALFABETO)  # 27

# Casos que la descomposición NFD no resuelve
_TRANSLIT = str.maketrans({
    "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ð": "d",
    "þ": "th", "ł": "l", "ı": "i",
})

_NO_LETRA = re.compile(r"[^a-z]+")
_ESPACIOS = re.compile(r" +")


def preprocesar(texto: str) -> str:
    """Pasa a minúsculas, quita diacríticos, translitera casos especiales y
    reemplaza todo carácter fuera de a-z por un espacio (colapsando repeticiones)."""
    t = texto.lower().translate(_TRANSLIT)
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = _NO_LETRA.sub(" ", t)
    return _ESPACIOS.sub(" ", t).strip()


# --- Limpieza de archivos de Project Gutenberg (Etapa 2, paso 1) ---------------

_INICIOS = [
    r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
    r"\*END\*THE SMALL PRINT![^\n]*",
]
_FINES = [
    r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK",
    r"End of (the )?Project Gutenberg",
    r"End of this Project Gutenberg",
    r"Fin del Proyecto Gutenberg",
    r"Fin de Project Gutenberg",
]


def quitar_licencia_gutenberg(texto: str) -> str:
    """Elimina el encabezado y la licencia de Project Gutenberg."""
    inicio = 0
    for patron in _INICIOS:
        m = re.search(patron, texto, flags=re.IGNORECASE)
        if m:
            inicio = max(inicio, m.end())
    fin = len(texto)
    for patron in _FINES:
        m = re.search(patron, texto[inicio:], flags=re.IGNORECASE)
        if m:
            fin = min(fin, inicio + m.start())
    cuerpo = texto[inicio:fin]
    # Líneas típicas de créditos al comienzo ("Produced by ...")
    cuerpo = re.sub(r"^\s*(Produced by|E-text prepared by)[^\n]*(\n[^\n]+)*\n\s*\n",
                    "", cuerpo, count=1, flags=re.IGNORECASE)
    return cuerpo
