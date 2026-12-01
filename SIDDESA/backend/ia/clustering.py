"""Módulo 2: Clustering de defectos (sin usar etiquetas)."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .. import config, conocimiento, estado, graficos
from ..dataset import requerir_dataset
from . import preprocesamiento as pp


def _reducir(emb):
    """Estandariza y reduce con PCA conservando el 95 % de la varianza (máx. 100 componentes)."""
    x = StandardScaler().fit_transform(emb)
    pca = PCA(n_components=0.95, svd_solver="full", random_state=config.SEMILLA).fit(x)
    if pca.n_components_ > 100:
        pca = PCA(n_components=100, random_state=config.SEMILLA).fit(x)
    return pca.transform(x), pca


def buscar_k(tarea, k_min=2, k_max=10):
    """Método del codo y coeficiente de silueta para elegir K."""
    requerir_dataset()
    emb = pp.embeddings_dataset(tarea, 0.0, 0.6)
    x, _ = _reducir(emb)
    inercias, siluetas, ks = [], [], list(range(k_min, k_max + 1))
    for i, k in enumerate(ks):
        tarea.avanzar(0.6 + 0.4 * i / len(ks), f"Probando K = {k}")
        km = KMeans(n_clusters=k, n_init=5, random_state=config.SEMILLA).fit(x)
        inercias.append(float(km.inertia_))
        siluetas.append(float(silhouette_score(x, km.labels_, sample_size=min(3000, len(x)),
                                               random_state=config.SEMILLA)))
    fig, (a1, a2) = graficos.plt.subplots(1, 2, figsize=(9, 3))
    a1.plot(ks, inercias, "o-", color="#1f4e79"); a1.set_title("Método del codo"); a1.set_xlabel("K")
    a2.plot(ks, siluetas, "o-", color="#c55a11"); a2.set_title("Coeficiente de silueta"); a2.set_xlabel("K")
    mejor = ks[int(np.argmax(siluetas))]
    return {"ks": ks, "inercias": inercias, "siluetas": siluetas, "k_sugerido": mejor,
            "grafico": graficos.a_base64(fig)}


def _eps_automatico(x, k):
    """eps para DBSCAN: mediana de la distancia de cada punto a su k-ésimo vecino."""
    d, _ = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x)
    return float(np.median(d[:, -1]))


def ejecutar(tarea, algoritmo="kmeans", k=6, eps=None, min_muestras=10, proyeccion="tsne",
             umbral=0.50):
    df = requerir_dataset()
    emb = pp.embeddings_dataset(tarea, 0.0, 0.5)
    tarea.avanzar(0.5, "Reduciendo dimensionalidad (PCA)...")
    x, pca = _reducir(emb)

    tarea.avanzar(0.55, f"Agrupando con {algoritmo.upper()}...")
    if algoritmo == "dbscan":
        # DBSCAN funciona mal con muchas dimensiones: se usan las 10 primeras componentes
        x = x[:, :10]
        eps = float(eps) if eps else round(_eps_automatico(x, int(min_muestras)), 3)
        etiquetas = DBSCAN(eps=eps, min_samples=int(min_muestras)).fit_predict(x)
    else:
        etiquetas = KMeans(n_clusters=int(k), n_init=10, random_state=config.SEMILLA).fit_predict(x)

    # Métricas (el ruido de DBSCAN, etiqueta -1, no se considera)
    validos = etiquetas >= 0
    n_grupos = len(set(etiquetas[validos]))
    metricas = {"grupos": n_grupos, "ruido": int((~validos).sum()),
                "varianza_pca": round(float(pca.explained_variance_ratio_.sum()), 3),
                "componentes_pca": int(pca.n_components_)}
    if n_grupos >= 2:
        metricas["silueta"] = round(float(silhouette_score(x[validos], etiquetas[validos],
                                    sample_size=min(3000, validos.sum()), random_state=config.SEMILLA)), 3)
        metricas["davies_bouldin"] = round(float(davies_bouldin_score(x[validos], etiquetas[validos])), 3)
    con_etiquetas = bool((df["etiqueta"] != "").any())
    if con_etiquetas:
        metricas["rand_ajustado"] = round(float(adjusted_rand_score(df["etiqueta"], etiquetas)), 3)

    # Proyección 2D para visualizar
    tarea.avanzar(0.65, f"Proyectando en 2D ({proyeccion.upper()})...")
    if proyeccion == "tsne":
        xy = TSNE(n_components=2, init="pca", random_state=config.SEMILLA,
                  perplexity=min(30, len(x) - 1)).fit_transform(x[:, :50])
    else:
        xy = x[:, :2]

    tarea.avanzar(0.9, "Preparando galerías y recomendaciones...")
    grupos = sorted(set(etiquetas))
    indices = {int(g): np.where(etiquetas == g)[0] for g in grupos}

    # Imágenes representativas: las más cercanas al centro de cada grupo
    representativas = {}
    for g, idx in indices.items():
        centro = x[idx].mean(0)
        orden = idx[np.argsort(np.linalg.norm(x[idx] - centro, axis=1))]
        representativas[g] = [int(i) for i in orden[:8]]

    recomendaciones = conocimiento.recomendar({g: idx for g, idx in indices.items() if g >= 0},
                                             emb, umbral=umbral)

    # Tabla de composición grupo vs. clase real
    composicion = None
    if con_etiquetas:
        tabla = pd.crosstab(etiquetas, df["etiqueta"])
        composicion = {"columnas": list(tabla.columns),
                       "filas": [{"grupo": int(g), "valores": [int(v) for v in fila]}
                                 for g, fila in zip(tabla.index, tabla.values)]}

    lista = []
    for g, idx in indices.items():
        item = {"grupo": g, "cantidad": int(len(idx)), "imagenes": representativas[g],
                "recomendacion": recomendaciones.get(g)}
        if con_etiquetas:
            vc = df["etiqueta"].iloc[idx].value_counts()
            item["etiqueta_dominante"] = vc.index[0]
            item["pureza"] = round(float(vc.iloc[0] / len(idx)), 3)
        lista.append(item)

    estado.clustering = {"etiquetas": etiquetas, "dataset": estado.dataset["id"]}
    return {"metricas": metricas, "grupos": lista, "composicion": composicion,
            "grafico": _grafico(xy, etiquetas, df["etiqueta"] if con_etiquetas else None, proyeccion),
            "algoritmo": algoritmo, "eps": eps}


def _grafico(xy, etiquetas, reales, proyeccion):
    n = 2 if reales is not None else 1
    fig, ejes = graficos.plt.subplots(1, n, figsize=(5.5 * n, 4.5))
    ejes = np.atleast_1d(ejes)
    for g in sorted(set(etiquetas)):
        m = etiquetas == g
        ejes[0].scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.7,
                        label="Ruido" if g < 0 else f"Grupo {g}",
                        color="#999999" if g < 0 else graficos.COLORES[g % 10])
    ejes[0].set_title(f"Grupos encontrados ({proyeccion.upper()})")
    ejes[0].legend(markerscale=3, fontsize=7)
    if reales is not None:
        for i, c in enumerate(sorted(reales.unique())):
            m = (reales == c).values
            ejes[1].scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.7, label=c, color=graficos.COLORES[i % 10])
        ejes[1].set_title("Clases reales (solo para comparar)")
        ejes[1].legend(markerscale=3, fontsize=7)
    return graficos.a_base64(fig)


def nombrar(asignaciones):
    """Guarda los nombres y mantenimientos que el usuario escribió para cada grupo."""
    df = requerir_dataset()
    if estado.clustering is None or estado.clustering["dataset"] != estado.dataset["id"]:
        raise ValueError("Primero ejecute el clustering sobre el dataset actual.")
    etiquetas = estado.clustering["etiquetas"]
    emb = pp.embeddings_dataset()
    car = pp.caracteristicas_dataset()
    grupos, nombres_por_imagen = [], np.array([""] * len(df), dtype=object)
    for a in asignaciones:
        nombre = (a.get("nombre") or "").strip()
        if not nombre:
            continue                                  # grupo sin nombre: se ignora
        idx = np.where(etiquetas == int(a["grupo"]))[0]
        nombres_por_imagen[idx] = nombre
        textura = car.iloc[idx][["glcm_contraste", "glcm_energia", "glcm_homogeneidad",
                                 "glcm_correlacion", "int_media", "int_desv", "area_afectada"]].mean()
        etq = ""
        if (df["etiqueta"] != "").any():
            vc = df["etiqueta"].iloc[idx].value_counts()
            etq = vc.index[0] if vc.iloc[0] / len(idx) >= 0.6 else ""
        grupos.append({"nombre": nombre, "mantenimiento": a.get("mantenimiento", "").strip(),
                       "criticidad": a.get("criticidad", "Media"), "indices": idx,
                       "textura": {k: round(float(v), 4) for k, v in textura.items()},
                       "etiqueta_original": etq, "rutas_ejemplo": list(df["ruta"].iloc[idx[:4]])})
    if not grupos:
        raise ValueError("Escriba el nombre de al menos un grupo.")
    conocimiento.agregar_grupos(grupos, emb, estado.dataset["id"])

    # Se guardan las clases por imagen: el clasificador puede entrenarse con ellas
    pd.DataFrame({"ruta": df["ruta"], "clase_cluster": nombres_por_imagen}).to_csv(
        config.DATASETS_DIR / estado.dataset["id"] / "clases_cluster.csv", index=False)
    return {"guardados": len(grupos)}
