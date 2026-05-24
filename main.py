import random
import time

import predict
import trainer

MODEL_PATH = "modelo_apple.keras"
META_PATH = "modelo_apple_meta.npz"

# Rangos aproximados observados en el dataset (escala normalizada)
RANGOS_SENSORES = {
    "Size":        (-6.0,  6.0),
    "Weight":      (-7.0,  6.0),
    "Sweetness":   (-7.0,  7.0),
    "Crunchiness": (-4.0,  8.0),
    "Juiciness":   (-5.0,  6.0),
    "Ripeness":    (-6.0,  7.0),
    "Acidity":     (-6.0,  6.0),
}


def medicion_sensores():
    """Simula una lectura de sensor para cada característica de la manzana."""
    valores = {
        nombre: random.uniform(low, high)
        for nombre, (low, high) in RANGOS_SENSORES.items()
    }
    return valores


def interfaz_prediccion_desde_sensores():
    print("\n🍎 Predicción de calidad de manzana desde sensores")
    print("Presiona Ctrl+C para detener.\n")

    while True:
        mediciones = medicion_sensores()
        features = list(mediciones.values())
        resultado = predict.predecir(features)

        print("─" * 40)
        print("Mediciones de sensores:")
        for nombre, valor in mediciones.items():
            print(f"  {nombre:<14}: {valor:>8.4f}")

        etiqueta = resultado["etiqueta"].upper()
        emoji = "✅" if resultado["etiqueta"] == "good" else "❌"
        print(f"\nResultado : {emoji} {etiqueta}")
        print(f"Confianza : {resultado['confianza']:.4f}")
        print("Probabilidades:")
        for clase, prob in resultado["probabilidades"].items():
            print(f"  {clase:<6}: {prob:.4f}")

        time.sleep(1)


def main():
    cargado = predict.cargar_modelo_y_meta(model_path=MODEL_PATH, meta_path=META_PATH)

    if cargado is None:
        print("No existe modelo entrenado. Entrenando nuevo modelo...")
        trainer.entrenar_y_guardar(model_path=MODEL_PATH, meta_path=META_PATH)
    else:
        print("✓ Modelo y metadatos cargados exitosamente.")

    interfaz_prediccion_desde_sensores()


if __name__ == "__main__":
    main()