# Código fuente – Estadio de madurez y vida útil de palta Hass

Autor: Patrik Miguel Coraldez Barauna – Ingeniería Informática y Sistemas, UNAMBA.

Dataset: 'Hass' Avocado Ripening Photographic Dataset (Mendeley Data), DOI 10.17632/3xd9n945v8.1
(https://doi.org/10.17632/3xd9n945v8.1). No se incluye en este ZIP por su tamaño (418 MB).

## Archivos

| Archivo | Descripción |
|---|---|
| `palta_hass.ipynb` | Cuaderno principal: carga del dataset, particiones por fruta (StratifiedGroupKFold, 5 particiones) y por condición (LOCO), línea base de color (RF/XGBoost), CNN (ResNet-18, EfficientNetV2-S, ConvNeXt-T) con CE y CORN, DINOv2 congelado, modelos multivista y vida útil restante (XGBoost, GRU, supervivencia en tiempo discreto, conformal). |
| `palta_hass_completo.ipynb` | Cuaderno principal ejecutado completo, con todas sus salidas (corrida final). |
| `revision/` | Análisis de la versión revisada, manifiestos de particiones y resultados en CSV (ver `revision/README.md`). |
| `vida_util.py` | Modelos de vida útil restante con fin de vida E4 y E5. |
| `analisis.py` | Tablas, figuras y tablas de la primera versión (las pruebas por imagen de McNemar fueron reemplazadas por las de `revision/`). |
| `gradcam_cpu.py` | Mapas Grad-CAM de un modelo entrenado. |
| `articulo/construir_sai.py` | Genera el Word con la plantilla SAI/IJACSA a partir de `articulo/articulo.md`. |
| `GUIA.md` | Guía paso a paso para reproducir todo. |
| `requirements.txt` | Dependencias (Python 3.12). |

## Cómo ejecutar

1. Crear un entorno: `python -m venv .venv` y `pip install -r requirements.txt`.
2. Descargar el dataset y descomprimirlo en `data/`.
3. Ejecutar `palta_hass.ipynb` (GPU recomendada; se usó una RTX 3050 Laptop de 6 GB).
4. `python vida_util.py resultados` y luego `python analisis.py resultados`.
5. Grad-CAM: `python gradcam_cpu.py resnet18 corn 0 resultados/articulo/fig6_gradcam.png`.

6. Análisis de la versión revisada: seguir el orden de `revision/README.md`.

Versión 2.0. Licencia MIT (ver `LICENSE`).
