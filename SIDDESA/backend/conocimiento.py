"""Base de conocimiento: clases nombradas por el usuario, su mantenimiento
y la "huella" de sus imágenes, para recomendar en datasets futuros.

Cómo se compara:
  * Cada imagen se representa con su embedding de MobileNetV2 (normalizado).
  * Se resta un vector medio de referencia (mu) guardado en la base, así las
    diferencias entre tipos de defecto se notan más (similitud coseno centrada).
  * Un grupo nuevo coincide con una clase guardada si:
      1) la similitud entre sus centroides es >= umbral (por defecto 0.50) y
      2) al menos el 40 % de sus imágenes está dentro del radio típico de esa
         clase (percentil 10 de similitud de sus imágenes originales).
  * Si no se cumplen ambas condiciones, el grupo se considera un tipo NUEVO y
    no se fuerza ninguna recomendación.
"""
import base64
import json
from datetime import datetime

import numpy as np

from . import config
from .dataset import miniatura_jpeg

PESO_CRITICIDAD = {"Baja": 0.3, "Media": 0.6, "Alta": 1.0}


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def cargar():
    if config.BASE_CONOCIMIENTO.exists():
        with open(config.BASE_CONOCIMIENTO, encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "mu": None, "n_mu": 0, "clases": []}


def guardar(base):
    with open(config.BASE_CONOCIMIENTO, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False, indent=1)


def resumen_publico(base=None):
    """Lista de clases sin los vectores (para mostrar en la interfaz)."""
    base = base or cargar()
    return [{k: v for k, v in c.items() if k not in ("centroide",)} for c in base["clases"]]


def buscar_por_nombre(nombre, base=None):
    """Busca una clase por su nombre o por la etiqueta original de carpeta."""
    base = base or cargar()
    n = str(nombre).strip().lower()
    for c in base["clases"]:
        if c["nombre"].strip().lower() == n or str(c.get("etiqueta_original", "")).lower() == n:
            return c
    return None


def peso_clase(nombre, base=None):
    c = buscar_por_nombre(nombre, base) if nombre else None
    return PESO_CRITICIDAD.get(c["criticidad"], 0.6) if c else 0.6


# ------------------------------------------------------------------ guardar
def agregar_grupos(grupos, emb_dataset, info_dataset):
    """grupos: lista de dicts con nombre, mantenimiento, criticidad, indices,
    textura (promedios), etiqueta_original y rutas de ejemplo."""
    base = cargar()
    E = _norm(emb_dataset)

    # 1) actualizar el vector medio de referencia con todo el dataset
    mu_ds, n_ds = E.mean(0), len(E)
    if base["mu"] is None:
        base["mu"], base["n_mu"] = mu_ds.tolist(), n_ds
    else:
        total = base["n_mu"] + n_ds
        mu = (np.array(base["mu"]) * base["n_mu"] + mu_ds * n_ds) / total
        base["mu"], base["n_mu"] = mu.tolist(), total
    mu = np.array(base["mu"], dtype=np.float32)

    ahora = datetime.now().strftime("%Y-%m-%d %H:%M")
    for g in grupos:
        idx = np.array(g["indices"])
        centroide = E[idx].mean(0)
        k = _norm(centroide - mu)
        sims = _norm(E[idx] - mu) @ k
        p10 = float(np.percentile(sims, 10))
        miniaturas = ["data:image/jpeg;base64," + base64.b64encode(miniatura_jpeg(r, 72)).decode()
                      for r in g["rutas_ejemplo"][:4]]

        existente = buscar_por_nombre(g["nombre"], base)
        if existente:   # misma clase: se combina la huella (promedio ponderado)
            n0, n1 = existente["n_imagenes"], len(idx)
            existente["centroide"] = ((np.array(existente["centroide"]) * n0 + centroide * n1) / (n0 + n1)).round(5).tolist()
            existente["umbral_p10"] = round((existente["umbral_p10"] * n0 + p10 * n1) / (n0 + n1), 4)
            existente["n_imagenes"] = n0 + n1
            existente["mantenimiento"] = g["mantenimiento"]
            existente["criticidad"] = g["criticidad"]
            existente["textura"] = g["textura"]
            existente["actualizado"] = ahora
            existente["datasets"] = sorted(set(existente.get("datasets", []) + [info_dataset]))
        else:
            base["clases"].append({
                "id": max([c["id"] for c in base["clases"]], default=0) + 1,
                "nombre": g["nombre"].strip(),
                "mantenimiento": g["mantenimiento"],
                "criticidad": g["criticidad"],
                "etiqueta_original": g.get("etiqueta_original", ""),
                "n_imagenes": int(len(idx)),
                "textura": g["textura"],
                "miniaturas": miniaturas,
                "centroide": centroide.round(5).tolist(),
                "umbral_p10": round(p10, 4),
                "datasets": [info_dataset],
                "creado": ahora, "actualizado": ahora,
            })
    guardar(base)
    return len(grupos)


# ------------------------------------------------------------------ recomendar
def recomendar(grupos_indices, emb_dataset, umbral=0.50, cobertura_min=0.40):
    """Para cada grupo devuelve la clase guardada que coincide, o None si es nueva."""
    base = cargar()
    if not base["clases"] or base["mu"] is None:
        return {g: None for g in grupos_indices}
    mu = np.array(base["mu"], dtype=np.float32)
    E = _norm(emb_dataset)
    K = _norm(np.array([c["centroide"] for c in base["clases"]]) - mu)
    p10 = np.array([c["umbral_p10"] for c in base["clases"]])

    salida = {}
    for g, idx in grupos_indices.items():
        Z = _norm(E[idx] - mu)
        c = _norm(E[idx].mean(0) - mu)
        sim = K @ c                                  # similitud de centroides
        cobertura = ((Z @ K.T) >= p10).mean(0)       # % de imágenes dentro del radio
        j = int(np.argmax(sim))
        clase = base["clases"][j]
        datos = {"similitud": round(float(sim[j]), 3), "cobertura": round(float(cobertura[j]), 3),
                 "id": clase["id"], "nombre": clase["nombre"], "mantenimiento": clase["mantenimiento"],
                 "criticidad": clase["criticidad"]}
        datos["coincide"] = bool(sim[j] >= umbral and cobertura[j] >= cobertura_min)
        salida[g] = datos if datos["coincide"] else {"coincide": False, "similitud": datos["similitud"],
                                                    "cobertura": datos["cobertura"]}
    return salida


# ------------------------------------------------------------------ edición
def editar(id_clase, cambios):
    base = cargar()
    for c in base["clases"]:
        if c["id"] == id_clase:
            for k in ("nombre", "mantenimiento", "criticidad"):
                if k in cambios and cambios[k] is not None:
                    c[k] = cambios[k]
            c["actualizado"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    guardar(base)


def eliminar(id_clase):
    base = cargar()
    base["clases"] = [c for c in base["clases"] if c["id"] != id_clase]
    if not base["clases"]:
        base["mu"], base["n_mu"] = None, 0
    guardar(base)


def importar(contenido):
    datos = json.loads(contenido)
    if "clases" not in datos or "mu" not in datos:
        raise ValueError("El archivo no tiene el formato de la base de conocimiento de SIDDESA.")
    guardar(datos)
    return len(datos["clases"])
