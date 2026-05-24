import threading
import time
import random
import predict

MODEL_PATH = "modelo_apple.keras"
META_PATH = "modelo_apple_meta.npz"

# Rangos aproximados de cada característica
RANGOS_SENSORES = {
    "Size":        (-6.0,  6.0),
    "Weight":      (-7.0,  6.0),
    "Sweetness":   (-7.0,  7.0),
    "Crunchiness": (-4.0,  8.0),
    "Juiciness":   (-5.0,  6.0),
    "Ripeness":    (-6.0,  7.0),
    "Acidity":     (-6.0,  6.0),
}

# Diccionario compartido donde cada hilo escribe su lectura
lecturas = {nombre: 0.0 for nombre in RANGOS_SENSORES}
lock = threading.Lock()


def hilo_sensor(nombre, low, high, intervalo=1.0):
    """
    Cada sensor corre en su propio hilo.
    Simula una lectura y la guarda en el diccionario compartido.
    """
    while True:
        valor = random.uniform(low, high)

        with lock:
            lecturas[nombre] = valor
            print(f"[Sensor {nombre}] Lectura: {valor:.4f}")

        time.sleep(intervalo)


def hilo_prediccion(intervalo=2.0):
    """
    Hilo dedicado a leer todas las lecturas actuales y predecir.
    Corre cada 2 segundos para dar tiempo a que los sensores actualicen.
    """
    while True:
        time.sleep(intervalo)

        with lock:
            features = [lecturas[nombre] for nombre in RANGOS_SENSORES]

        resultado = predict.predecir(features)

        etiqueta = resultado["etiqueta"].upper()
        emoji = "✅" if resultado["etiqueta"] == "good" else "❌"

        print("\n" + "=" * 40)
        print(f"  PREDICCIÓN: {emoji} {etiqueta}")
        print(f"  Confianza : {resultado['confianza']:.4f}")
        print("=" * 40 + "\n")


def main():
    print("Sistema de predicción con threads\n")

    # Verifica que el modelo esté disponible
    if predict.cargar_modelo_y_meta(MODEL_PATH, META_PATH) is None:
        print("No hay modelo entrenado. Corre primero trainer.py")
        return

    hilos = []

    # Un hilo por cada sensor
    for nombre, (low, high) in RANGOS_SENSORES.items():
        t = threading.Thread(
            target=hilo_sensor,
            args=(nombre, low, high),
            daemon=True
        )
        hilos.append(t)
        t.start()

    # Hilo de predicción
    t_pred = threading.Thread(target=hilo_prediccion, daemon=True)
    t_pred.start()

    # Mantiene el programa corriendo
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nSistema detenido.")


if __name__ == "__main__":
    main()