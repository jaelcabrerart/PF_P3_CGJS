import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report

MODEL_PATH = "modelo_apple.keras"
META_PATH = "modelo_apple_meta.npz"
DATASET_PATH = "apple_quality_clean.csv"


def cargar_datos(dataset_path=DATASET_PATH):
    """
    Carga el CSV limpio.
    Features: Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, Acidity (7 columnas)
    Etiqueta: Quality (good / bad)
    """
    data = pd.read_csv(dataset_path)

    # Las primeras 7 columnas son features, la última es la etiqueta
    X = data.iloc[:, 0:7].astype(np.float32).to_numpy()
    etiquetas = data.iloc[:, 7].astype(str).to_numpy()

    class_names = np.unique(etiquetas)  # ['bad', 'good']
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    y = np.array([class_to_index[label] for label in etiquetas], dtype=np.int32)

    return X, y, class_names


def construir_modelo(num_classes):
    """
    Red neuronal con una capa extra respecto al proyecto original.
    Usamos Dropout para evitar overfitting en un dataset pequeño (~4000 filas).
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(7,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def entrenar_modelo(X, y, class_names, epochs=100, batch_size=32):
    """
    Divide los datos 80/20, normaliza con estadísticos de entrenamiento,
    entrena y evalúa con classification_report.
    """
    rng = np.random.default_rng(seed=42)
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)
    X = X[indices]
    y = y[indices]

    split = max(1, int(0.2 * len(X)))
    X_val, y_val = X[:split], y[:split]
    X_train, y_train = X[split:], y[split:]

    # Normalizamos con estadísticos del set de entrenamiento
    # (aunque las features ya vienen escaladas, puede haber ligeras diferencias de rango)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std

    model = construir_modelo(num_classes=len(np.unique(y)))

    # EarlyStopping: detiene el entrenamiento si la val_loss no mejora en 10 épocas
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X_train_norm,
        y_train,
        validation_data=(X_val_norm, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )

    # Evaluación detallada con scikit-learn
    y_pred = np.argmax(model.predict(X_val_norm, verbose=0), axis=1)
    print("\n--- Reporte de clasificación ---")
    print(classification_report(y_val, y_pred, target_names=class_names))

    val_loss, val_acc = model.evaluate(X_val_norm, y_val, verbose=0)
    print(f"Validación final — loss: {val_loss:.4f}, accuracy: {val_acc:.4f}")

    return model, mean, std, history


def guardar_modelo(model, mean, std, class_names,
                   model_path=MODEL_PATH, meta_path=META_PATH):
    model.save(model_path)
    np.savez(meta_path, mean=mean, std=std, class_names=class_names)


def entrenar_y_guardar(dataset_path=DATASET_PATH,
                       model_path=MODEL_PATH,
                       meta_path=META_PATH):
    X, y, class_names = cargar_datos(dataset_path)
    model, mean, std, _ = entrenar_modelo(X, y, class_names)
    guardar_modelo(model, mean, std, class_names, model_path, meta_path)
    print(f"\n✓ Modelo guardado en: {model_path}")
    print(f"✓ Metadatos guardados en: {meta_path}")


if __name__ == "__main__":
    entrenar_y_guardar()