"""Inicia SIDDESA: levanta el servidor local y abre el navegador."""
import threading
import time
import webbrowser

import uvicorn

PUERTO = 8000

if __name__ == "__main__":
    print("=" * 60)
    print(" SIDDESA - Sistema Inteligente para la Detección de")
    print(" Defectos en Superficies de Acero")
    print(f" Abra en su navegador: http://127.0.0.1:{PUERTO}")
    print(" Para detener la aplicación cierre esta ventana o pulse Ctrl+C")
    print("=" * 60)
    threading.Thread(target=lambda: (time.sleep(3), webbrowser.open(f"http://127.0.0.1:{PUERTO}")),
                     daemon=True).start()
    uvicorn.run("backend.main:app", host="127.0.0.1", port=PUERTO, log_level="warning")
