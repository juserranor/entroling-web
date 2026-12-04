"""Exporta los modelos y resultados a JSON para la página web (carpeta web/data)."""

from __future__ import annotations

import json
import math
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_WEB_DATA = RAIZ / "web" / "data"


def _limpiar(obj, dec=6):
    if isinstance(obj, float):
        if math.isinf(obj) or math.isnan(obj):
            return None
        return round(obj, dec)
    if isinstance(obj, dict):
        return {k: _limpiar(v, dec) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpiar(v, dec) for v in obj]
    return obj


def guardar(nombre: str, datos, dec: int = 6) -> Path:
    DIR_WEB_DATA.mkdir(parents=True, exist_ok=True)
    ruta = DIR_WEB_DATA / nombre
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(_limpiar(datos, dec), f, ensure_ascii=False, separators=(",", ":"))
    return ruta
