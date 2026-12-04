# Análisis de reseñas de Walmart México

Framework en Python para limpiar y analizar reseñas de la aplicación de Walmart México para iOS, entrenar modelos y generar resultados.

## Requisitos

- Python 3.10 o superior.
- Bibliotecas: `pandas`, `scikit-learn`, `matplotlib`, `seaborn` y `joblib`.
- Conexión a internet para consultar reseñas nuevas del feed RSS de Apple.

Instala las bibliotecas con:

```bash
python -m pip install pandas scikit-learn matplotlib seaborn joblib
```

## Ejecución

Desde la carpeta del proyecto, ejecuta:

```bash
python main.py
```

El programa descarga reseñas del feed RSS y las guarda en `data/raw/`. Si la descarga no devuelve datos y existe el respaldo `data/raw/walmart_reviews_raw.csv`, utiliza ese archivo. Después ejecuta las etapas de limpieza, preprocesamiento, análisis exploratorio, entrenamiento, evaluación y generación del reporte.

## Archivos de salida

- `data/raw/`: datos originales y respaldo CSV.
- `data/interim/`: datos limpios.
- `data/processed/`: datos preprocesados.
- `models/`: modelos y vectorizadores entrenados.
- `reports/`: métricas, reporte ejecutivo y visualizaciones.

El flujo principal se coordina desde `main.py`. Los demás archivos `.py` contienen los módulos de carga, limpieza, procesamiento de texto, análisis exploratorio, entrenamiento, evaluación y generación de reportes.
