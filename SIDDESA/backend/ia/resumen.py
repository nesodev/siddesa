"""Módulo 5: Resumen automático de texto (TextRank extractivo y mT5 abstractivo opcional)."""
import io
import re

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PALABRAS_VACIAS = set("""
a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e el ella
ellas ellos en entre era eran es esa esas ese eso esos esta estaba estado estan estas este esto estos
fue fueron ha han hasta hay la las le les lo los mas me mi mientras muy no nos o otra otras otro otros
para pero poco por porque que quien se sea segun ser si sin sobre su sus tambien tanto te tiene tienen
todo todos tras tu un una uno unos y ya the of and to in is are for on with by as be this that from at or an
""".split())

MODELO_MT5 = "csebuetnlp/mT5_multilingual_XLSum"
_mt5 = {"modelo": None, "tokenizador": None}


def leer_archivo(nombre, contenido):
    if nombre.lower().endswith(".pdf"):
        from pypdf import PdfReader
        lector = PdfReader(io.BytesIO(contenido))
        return "\n".join(p.extract_text() or "" for p in lector.pages)
    return contenido.decode("utf-8", errors="ignore")


def limpiar(texto):
    texto = re.sub(r"-\n(\w)", r"\1", texto)       # palabras cortadas por guion al final de línea
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def oraciones(texto):
    partes = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡0-9•])", limpiar(texto))
    return [p.strip() for p in partes if len(p.split()) >= 4]


def textrank(texto, n_oraciones=None, porcentaje=None):
    lista = oraciones(texto)
    if len(lista) < 3:
        raise ValueError("El texto es muy corto: se necesitan al menos 3 oraciones.")
    if porcentaje:
        n_oraciones = max(1, round(len(lista) * porcentaje / 100))
    n_oraciones = min(int(n_oraciones or 5), len(lista))

    # Grafo de similitud entre oraciones (TF-IDF + coseno) y PageRank
    tfidf = TfidfVectorizer(stop_words=list(PALABRAS_VACIAS), lowercase=True)
    matriz = tfidf.fit_transform(lista)
    similitud = cosine_similarity(matriz)
    np.fill_diagonal(similitud, 0)
    puntajes = nx.pagerank(nx.from_numpy_array(similitud))
    elegidas = sorted(sorted(puntajes, key=puntajes.get, reverse=True)[:n_oraciones])
    resumen = " ".join(lista[i] for i in elegidas)

    # Palabras clave: términos con mayor peso TF-IDF total
    pesos = np.asarray(matriz.sum(0)).ravel()
    vocab = np.array(tfidf.get_feature_names_out())
    claves = [w for w in vocab[np.argsort(pesos)[::-1]] if len(w) > 3][:10]
    return {"resumen": resumen, "oraciones_total": len(lista), "oraciones_resumen": n_oraciones,
            "palabras_clave": claves,
            "ranking": [{"oracion": lista[i], "puntaje": round(puntajes[i], 4)} for i in elegidas]}


# ------------------------------------------------------------------ ROUGE simple
def _ngramas(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _f1(a, b):
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    comunes = sum((ca & cb).values())
    if not a or not b or comunes == 0:
        return 0.0
    p, r = comunes / len(a), comunes / len(b)
    return 2 * p * r / (p + r)


def _lcs(a, b):
    tabla = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            tabla[i][j] = tabla[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(tabla[i - 1][j], tabla[i][j - 1])
    return tabla[-1][-1]


def rouge(resumen, referencia):
    a = re.findall(r"\w+", resumen.lower())
    b = re.findall(r"\w+", referencia.lower())
    lcs = _lcs(a, b)
    rl = 0.0 if lcs == 0 else 2 * (lcs / len(a)) * (lcs / len(b)) / ((lcs / len(a)) + (lcs / len(b)))
    return {"rouge1": round(_f1(_ngramas(a, 1), _ngramas(b, 1)), 4),
            "rouge2": round(_f1(_ngramas(a, 2), _ngramas(b, 2)), 4), "rougeL": round(rl, 4)}


# ------------------------------------------------------------------ mT5 (opcional)
def mt5_instalado():
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def abstractivo(tarea, texto, max_palabras=120):
    """Resumen abstractivo con mT5. La primera vez descarga el modelo (~2.3 GB)."""
    if not mt5_instalado():
        raise ValueError("El resumen abstractivo es opcional. Instale sus librerías con "
                         "'instalar_opcional_mt5.bat' y vuelva a intentarlo.")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from .. import estado
    if _mt5["modelo"] is None:
        tarea.avanzar(0.1, "Cargando/descargando el modelo mT5 (la primera vez puede tardar)...")
        _mt5["tokenizador"] = AutoTokenizer.from_pretrained(MODELO_MT5)
        _mt5["modelo"] = AutoModelForSeq2SeqLM.from_pretrained(MODELO_MT5)
    disp = estado.get_dispositivo()
    modelo = _mt5["modelo"].to(disp)
    tarea.avanzar(0.6, f"Generando resumen ({disp.type.upper()})...")
    entrada = _mt5["tokenizador"](limpiar(texto), return_tensors="pt", truncation=True, max_length=512).to(disp)
    salida = modelo.generate(**entrada, max_length=int(max_palabras * 1.5), num_beams=4, no_repeat_ngram_size=2)
    return {"resumen": _mt5["tokenizador"].decode(salida[0], skip_special_tokens=True)}
