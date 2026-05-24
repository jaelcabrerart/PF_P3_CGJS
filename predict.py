import os
import numpy as np
import pandas as pd
import tensorflow as tf

MODEL_PATH = "modelo_apple.keras"
META_PATH = "modelo_apple_meta.npz"
DATASET_PATH = "apple_quality_clean.csv"

FEATURE_NAMES = ["Size", "Weight", "Sweetness", "Crunchiness",
                 "Juiciness", "Ripeness", "Acidity"]


def cargar_modelo_y_meta(model_path=MODEL_PATH, meta_path=META_PATH):
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None

    model = tf.keras.models.load_model(model_path)
    meta = np.load(meta_path, allow_pickle=True)

    mean = meta["mean"].astype(np.float32)
    std = meta["std"].astype(np.float32)
    class_names = meta["class_names"]

    return model, mean, std, class_names


def predecir(features, model_path=MODEL_PATH, meta_path=META_PATH):
    """
    Recibe una lista de 7 valores numéricos en el orden:
    [Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, Acidity]
    Devuelve etiqueta, confianza y probabilidades por clase.
    """
    cargado = cargar_modelo_y_meta(model_path, meta_path)

    if cargado is None:
        raise FileNotFoundError(
            "No se encontró modelo o metadatos. Ejecuta primero el entrenamiento."
        )

    model, mean, std, class_names = cargado

    x = np.asarray(features, dtype=np.float32).reshape(1, 7)
    x_norm = (x - mean) / std

    probs = model.predict(x_norm, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "etiqueta": str(class_names[pred_idx]),
        "confianza": float(probs[pred_idx]),
        "probabilidades": {
            str(class_names[i]): float(probs[i]) for i in range(len(class_names))
        },
    }


def predecir_desde_fila_csv(row_index=0, dataset_path=DATASET_PATH):
    data = pd.read_csv(dataset_path)
    features = data.iloc[row_index, 0:7].astype(np.float32).to_numpy()
    return predecir(features)