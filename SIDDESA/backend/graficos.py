"""Funciones de apoyo para generar gráficos con Matplotlib y enviarlos como imagen base64."""
import base64
import io

import matplotlib
matplotlib.use("Agg")          # sin ventanas (se ejecuta en el servidor)
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORES = plt.cm.tab10.colors


def a_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def matriz_confusion(cm, clases, titulo="Matriz de confusión"):
    fig, ax = plt.subplots(figsize=(1.1 * len(clases) + 2, 1.0 * len(clases) + 1.5))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(clases)), clases, rotation=45, ha="right")
    ax.set_yticks(range(len(clases)), clases)
    for i in range(len(clases)):
        for j in range(len(clases)):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    return a_base64(fig)


def barras(etiquetas, valores, titulo, xlabel="", horizontal=False, color="#1f4e79"):
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(etiquetas) + 1.2) if horizontal else (6, 3))
    if horizontal:
        ax.barh(etiquetas, valores, color=color)
        ax.invert_yaxis()
    else:
        ax.bar(etiquetas, valores, color=color)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    return a_base64(fig)
