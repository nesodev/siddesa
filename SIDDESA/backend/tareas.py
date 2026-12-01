"""Tareas en segundo plano con progreso y tiempos.

Los procesos largos (cargar dataset, extraer características, entrenar...)
se ejecutan en un hilo. El frontend consulta /api/tareas/{id} cada medio
segundo para mostrar el avance, el tiempo transcurrido y el tiempo restante.
"""
import threading
import time
import traceback
import uuid

_tareas = {}
_lock = threading.Lock()


class Tarea:
    def __init__(self, nombre):
        self.id = uuid.uuid4().hex[:8]
        self.nombre = nombre
        self.estado = "ejecutando"   # ejecutando | terminada | error
        self.progreso = 0.0          # 0 a 1
        self.mensaje = "Iniciando..."
        self.inicio = time.time()
        self.fin = None
        self.resultado = None
        self.error = None

    def avanzar(self, progreso, mensaje=None):
        self.progreso = max(0.0, min(1.0, progreso))
        if mensaje:
            self.mensaje = mensaje

    def a_dict(self):
        fin = self.fin or time.time()
        transcurrido = fin - self.inicio
        restante = None
        if self.estado == "ejecutando" and self.progreso > 0.02:
            restante = transcurrido / self.progreso * (1 - self.progreso)
        return {
            "id": self.id, "nombre": self.nombre, "estado": self.estado,
            "progreso": round(self.progreso, 3), "mensaje": self.mensaje,
            "transcurrido_s": round(transcurrido, 1),
            "restante_s": round(restante, 1) if restante is not None else None,
            "resultado": self.resultado if self.estado == "terminada" else None,
            "error": self.error,
        }


def lanzar(nombre, funcion, *args, **kwargs):
    """Ejecuta funcion(tarea, *args) en un hilo y devuelve el id de la tarea."""
    tarea = Tarea(nombre)
    with _lock:
        _tareas[tarea.id] = tarea

    def correr():
        try:
            tarea.resultado = funcion(tarea, *args, **kwargs)
            tarea.progreso = 1.0
            tarea.mensaje = "Completado"
            tarea.estado = "terminada"
        except Exception as e:  # se muestra el error en la interfaz
            traceback.print_exc()
            tarea.error = str(e)
            tarea.estado = "error"
        finally:
            tarea.fin = time.time()
            if tarea.resultado is not None and isinstance(tarea.resultado, dict):
                tarea.resultado["tiempo_total_s"] = round(tarea.fin - tarea.inicio, 2)

    threading.Thread(target=correr, daemon=True).start()
    return tarea.id


def obtener(id_tarea):
    return _tareas.get(id_tarea)
