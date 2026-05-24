# Sistema de Predicción de Calidad de Manzanas

Sistema de predicción de calidad de manzanas diseñado e implementado con una red neural
de aprendizaje automático supervisado por medio de TensorFlow.

## Instalación de dependencias

1. Crea un entorno virtual con Python 3.11 (requerido por TensorFlow):
```bash
   python -m venv venv
```
2. Activa el entorno virtual:
```bash
   # Git Bash / Mac / Linux:
   source venv/Scripts/activate
   # CMD de Windows:
   venv\Scripts\activate
```
3. Instala las dependencias:
```bash
   pip install -r requirements.txt
```
4. Limpia el dataset (solo la primera vez):
```bash
   python clean_data.py
```
5. Ejecuta el proyecto:
```bash
   python main.py
```

## Características

- Se entrena la red desde un archivo `.csv` con 8 campos a manipular:
  `Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, Acidity, Quality`.

- Por medio de TensorFlow y Keras se crea un modelo predictivo del campo `Quality`,
  cuyo valor puede ser `good` o `bad`.

- El archivo `trainer.py` crea dicho modelo a través de las funciones:
  - `cargar_datos()` — lee el CSV limpio y prepara features y etiquetas.
  - `construir_modelo()` — define la arquitectura de la red neuronal.
  - `entrenar_modelo()` — entrena, valida y genera el reporte de clasificación.
  - `guardar_modelo()` — persiste el modelo y sus metadatos en disco.
  - `entrenar_y_guardar()` — orquesta todo el flujo anterior.

- La red neuronal utiliza capas `Dropout` para evitar overfitting dado el tamaño
  del dataset (~4,000 registros), y un callback `EarlyStopping` que detiene el
  entrenamiento automáticamente cuando la pérdida de validación deja de mejorar.

- La red neuronal utiliza un archivo de extensión `.npz` como complemento de
  metadatos optimizados en arreglos (media y desviación estándar del set de
  entrenamiento) para mayor precisión en la predicción.

- Después de las fases de carga de datos, entrenamiento y guardado, el sistema
  genera dos archivos:
  - `modelo_apple.keras`
  - `modelo_apple_meta.npz`

- Los archivos anteriores son leídos por `main.py`, donde se encuentra la lógica
  de predicción. Es decir, la construcción del modelo la lleva a cabo `trainer.py`
  y la implementación de dicho modelo la ejecuta `main.py` apoyándose en `predict.py`.

- En `main.py` se encuentra una función que simula la lectura de los 7 sensores,
  cuyos valores son procesados por la función predictiva del sistema desde los
  archivos generados en las fases previas. Este método imprime las mediciones
  de cada sensor y la etiqueta (`good` / `bad`) asignada según el entrenamiento,
  junto con el nivel de confianza de la predicción.

## Estructura del proyecto

apple_quality/
├── apple_quality.csv          # Dataset original
├── apple_quality_clean.csv    # Dataset limpio (generado por clean_data.py)
├── clean_data.py              # Script de limpieza del dataset
├── trainer.py                 # Construcción y entrenamiento del modelo
├── predict.py                 # Lógica de inferencia
├── main.py                    # Punto de entrada y simulación de sensores
├── requirements.txt           # Dependencias del proyecto
├── .gitignore
└── README.md

## Dataset

- **Fuente:** [Apple Quality — Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/apple-quality)
- **Registros:** 4,000 manzanas tras limpieza
- **Clases:** `good` (2,004) / `bad` (1,996) — prácticamente balanceado

## NOTA

Los archivos resultantes (`modelo_apple.keras`, `modelo_apple_meta.npz`) y la función
de predicción (`predict.py`) son los que se implementan en el microcontrolador destino,
equivalente al rol que cumple `main.py` en el ESP32 del proyecto original.