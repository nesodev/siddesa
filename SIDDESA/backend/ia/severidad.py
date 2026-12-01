"""Módulo 3: Predicción del índice de severidad (0 a 100).

Índice = 100 * (0.5 * área afectada + 0.3 * contraste normalizado + 0.2 * peso de la clase)
  - área afectada: proporción de la imagen con defecto (cajas XML o segmentación)
  - contraste normalizado: contraste GLCM / percentil 95 del dataset (máx. 1)
  - peso de la clase: criticidad de la base de conocimiento (Baja 0.3, Media 0.6, Alta 1.0)

El modelo de regresión aprende a estimar ese índice SOLO con características de la
imagen (textura y área segmentada), para poder usarlo en imágenes nuevas sin anotaciones.
"""
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

from .. import config, conocimiento, graficos
from ..dataset import etiquetas_por_fuente, fuentes_disponibles, requerir_dataset
from . import preprocesamiento as pp

ARCHIVO = config.MODELOS_DIR / "severidad.joblib"
COLUMNAS = ["glcm_contraste", "glcm_energia", "glcm_homogeneidad", "glcm_correlacion",
            "int_media", "int_desv", "int_p5", "int_p95", "area_afectada"] + pp.NOMBRES_LBP
UMBRALES = {"observacion": 35, "rechazo": 65}

_cache = {"datos": None}


def indice(area, contraste, p95_contraste, peso):
    c = np.clip(np.asarray(contraste) / p95_contraste, 0, 1)
    return 100 * (0.5 * np.asarray(area) + 0.3 * c + 0.2 * np.asarray(peso))


def categoria(valor, umbrales=None):
    u = umbrales or UMBRALES
    if valor >= u["rechazo"]:
        return "Rechazo"
    if valor >= u["observacion"]:
        return "Observación"
    return "Aceptable"


def entrenar(tarea, fuente=None, u_obs=35, u_rech=65):
    df = requerir_dataset()
    car = pp.caracteristicas_dataset(tarea, 0.0, 0.6)
    # clase de cada imagen (para el peso de criticidad), si hay alguna fuente disponible
    if fuente is None:
        fuente = (fuentes_disponibles() or [None])[-1]
    clases = etiquetas_por_fuente(fuente) if fuente else None
    base = conocimiento.cargar()
    pesos = np.array([conocimiento.peso_clase(c, base) for c in clases]) if clases is not None else np.full(len(df), 0.6)

    p95 = float(np.percentile(car["glcm_contraste"], 95))
    # Índice objetivo: con el área de las anotaciones XML si existen; si no, con el área segmentada
    area = car["area_anotada"].fillna(car["area_afectada"])
    y = indice(area, car["glcm_contraste"], p95, pesos)
    X = car[COLUMNAS].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.15, random_state=config.SEMILLA)

    candidatos = {
        "Random Forest": (RandomForestRegressor(random_state=config.SEMILLA, n_jobs=-1),
                          {"n_estimators": [100, 200], "max_depth": [None, 12]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=config.SEMILLA),
                              {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]}),
    }
    resultados, modelos = [], {}
    for i, (nombre, (modelo, grilla)) in enumerate(candidatos.items()):
        tarea.avanzar(0.6 + 0.35 * i / 2, f"Entrenando {nombre} (validación cruzada 5 particiones)...")
        busqueda = GridSearchCV(modelo, grilla, cv=5, scoring="r2", n_jobs=-1).fit(X_tr, y_tr)
        pred = busqueda.best_estimator_.predict(X_te)
        resultados.append({"modelo": nombre, "r2_cv": round(busqueda.best_score_, 4),
                           "mae": round(mean_absolute_error(y_te, pred), 3),
                           "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
                           "r2": round(r2_score(y_te, pred), 4),
                           "parametros": busqueda.best_params_})
        modelos[nombre] = busqueda.best_estimator_

    # Se elige el mejor según la validación cruzada (el conjunto de prueba solo se reporta)
    mejor = max(resultados, key=lambda r: r["r2_cv"])["modelo"]
    umbrales = {"observacion": float(u_obs), "rechazo": float(u_rech)}
    datos = {"modelo": modelos[mejor], "nombre": mejor, "columnas": COLUMNAS, "p95_contraste": p95,
             "umbrales": umbrales, "resultados": resultados, "fuente": fuente,
             "dataset": df.shape[0], "fecha": datetime.now().strftime("%Y-%m-%d %H:%M")}
    joblib.dump(datos, ARCHIVO)
    _cache["datos"] = datos

    cats = [categoria(v, umbrales) for v in y]
    return {**resumen(datos), "distribucion": {c: cats.count(c) for c in ("Aceptable", "Observación", "Rechazo")},
            "grafico_hist": _histograma(y, umbrales), "fuente_area": car["fuente_area"].value_counts().to_dict()}


def cargar_modelo():
    if _cache["datos"] is None and ARCHIVO.exists():
        _cache["datos"] = joblib.load(ARCHIVO)
    return _cache["datos"]


def resumen(datos=None):
    datos = datos or cargar_modelo()
    if datos is None:
        return None
    imp = datos["modelo"].feature_importances_
    orden = np.argsort(imp)[::-1][:12]
    return {"mejor": datos["nombre"], "resultados": datos["resultados"], "umbrales": datos["umbrales"],
            "fecha": datos["fecha"], "fuente": datos["fuente"],
            "grafico_importancia": graficos.barras([datos["columnas"][i] for i in orden], imp[orden],
                                                    "Importancia de variables", horizontal=True)}


def _histograma(y, u):
    fig, ax = graficos.plt.subplots(figsize=(6, 3))
    ax.hist(y, bins=30, color="#1f4e79", alpha=0.85)
    ax.axvline(u["observacion"], color="#c55a11", ls="--", label="Observación")
    ax.axvline(u["rechazo"], color="#c00000", ls="--", label="Rechazo")
    ax.set_title("Distribución del índice de severidad"); ax.set_xlabel("Índice (0-100)"); ax.legend()
    return graficos.a_base64(fig)


def evaluar(gris, clase=None, cajas_json=""):
    """Severidad de una sola imagen: valor del modelo y valor por fórmula."""
    car, fuente = pp.caracteristicas_textura(gris, cajas_json)
    area = car["area_anotada"] if cajas_json else car["area_afectada"]
    datos = cargar_modelo()
    peso = conocimiento.peso_clase(clase)
    if datos is None:     # sin modelo entrenado: solo fórmula con p95 de referencia
        valor = float(indice(area, car["glcm_contraste"], 20.0, peso))
        return {"severidad": round(valor, 1), "categoria": categoria(valor), "metodo": "fórmula",
                "area_afectada": round(area, 3), "fuente_area": fuente}
    x = np.array([[car[c] for c in datos["columnas"]]])
    valor = float(np.clip(datos["modelo"].predict(x)[0], 0, 100))
    formula = float(indice(area, car["glcm_contraste"], datos["p95_contraste"], peso))
    return {"severidad": round(valor, 1), "severidad_formula": round(formula, 1),
            "categoria": categoria(valor, datos["umbrales"]), "metodo": datos["nombre"],
            "area_afectada": round(area, 3), "fuente_area": fuente}
