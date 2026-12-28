# Guía: de la descarga del dataset al artículo listo

Proyecto: **estadio de maduración y vida útil remanente de palta Hass**
Equipo: RTX 3050 Laptop (6 GB VRAM), 8 GB RAM, Windows 11.
Notebook: [palta_hass.ipynb](palta_hass.ipynb)

---

## Paso 1. Instalar Python 3.12

Tienes Python 3.14, que es muy nuevo y algunas librerías (PyTorch, XGBoost, OpenCV) pueden no tener versión para él todavía. Usa 3.12 solo para este proyecto:

```powershell
winget install Python.Python.3.12
```

Cierra y vuelve a abrir la terminal.

## Paso 2. Crear el entorno e instalar librerías

Desde la carpeta `funda`:

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

(Si PowerShell bloquea el script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y repite.)

PyTorch con CUDA (tu driver soporta CUDA 13, así que la versión cu128 funciona):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

El resto:

```powershell
pip install timm grad-cam lifelines xgboost scikit-learn pandas openpyxl opencv-python matplotlib tqdm jupyterlab ipykernel
```

Comprueba que PyTorch ve la GPU (debe imprimir `True`):

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Paso 3. Descargar el dataset

1. Abre https://data.mendeley.com/datasets/3xd9n945v8/1
2. Pulsa **Download All** (es un .zip de varios GB).
3. Crea la carpeta `funda\data_raw` y mueve ahí el .zip.

El notebook lo descomprime solo en `funda\data` la primera vez.

## Paso 4. Abrir el notebook

```powershell
jupyter lab
```

Abre `palta_hass.ipynb` y verifica que el kernel sea el Python del `.venv`. Si estás en VS Code, elige el intérprete `.venv` arriba a la derecha.

**Antes de una corrida larga:** conecta el cargador, pon Windows en *Máximo rendimiento* y desactiva la suspensión (Configuración → Sistema → Energía → "Suspender: Nunca").

## Paso 5. Ejecutar por secciones (en orden)

| Sección | Qué hace | Tiempo aprox. en tu GPU |
|---|---|---|
| 0–1 | Descomprime, lee el Excel. **Revisa `COLS`** (nombres de columnas) y corrige si sale `None`. | 5–10 min |
| 2 | Calcula días restantes y frutas censuradas. Revisa las figuras. | 1 min |
| 3–4 | Particiones por fruta + caché 256 px | 10–15 min (una sola vez) |
| 5 | Modelo 1: color + RF/XGBoost | 5 min |
| 6 | Modelos 2, 3 y 5: ResNet-18, EfficientNetV2-S, ConvNeXt-Tiny × (CE, CORN) | **~2.5 h** con 1 fold |
| 6 (LOCO) | Mejor modelo dejando fuera cada condición | ~1.5 h |
| 7 | Modelo 4: DINOv2 + embeddings | 10 min |
| 8–11 | Multivista+T, GRU, supervivencia, conformal | 15–30 min |
| 12–13 | Grad-CAM y tabla final | 2 min |

Todo se guarda en `funda\resultados\` (`resultados.csv`, pesos `.pt`, `gradcam.png`).

**Consejos:**
- Primera pasada rápida: deja `FOLDS_TO_RUN = [0]` y en `ARCHS` solo `resnet18` para comprobar que todo funciona de punta a punta.
- Si sale `CUDA out of memory`, baja el número de `BS_CNN` de ese modelo (por ejemplo 24 → 16).
- Pasada final para el artículo: `FOLDS_TO_RUN = [0,1,2,3,4]`. Serán unas 12 h para la sección 6; déjalo corriendo de noche, una arquitectura por noche si hace falta.

## Paso 6. Del resultado al análisis

1. **Tabla principal:** media ± desviación estándar en los 5 folds (accuracy, F1 macro, QWK; MAE en días; índice C; cobertura conformal).
2. **Pruebas estadísticas:** compara el mejor modelo contra la réplica de ResNet-18 con prueba de Wilcoxon por fold o McNemar sobre las predicciones. Sin esto, un revisor dirá que las diferencias pueden ser ruido.
3. **Ablaciones** (ya están en el notebook): 1 vista vs. multivista, con y sin temperatura, CE vs. CORN, regresión vs. supervivencia.
4. **Generalización:** resultados LOCO por separado. Es la parte más interesante para la industria.
5. **Figuras:** matriz de confusión del mejor modelo, curvas de supervivencia por condición, MAE vs. día del experimento, ejemplos de Grad-CAM, intervalos conformales de 2–3 frutas a lo largo del tiempo.

## Paso 7. Escribir el artículo

Estructura (IMRaD):

1. **Introducción:** importancia de la palta Hass (Perú como exportador), problema de la vida útil en la cadena de frío, vacío: nadie usó temperatura como entrada, fusión de vistas, modelado temporal, métodos ordinales, censura ni incertidumbre.
2. **Trabajos relacionados:** Xavier et al. (2024, *Foods*), el preprint de 2026, firmeza con smartphone, hiperespectral, ViT fresco/podrido.
3. **Materiales y métodos:** dataset, definición de fin de vida útil y censura, particiones por fruta y LOCO, cada modelo, métricas, hardware (RTX 3050, 6 GB) y tiempos.
4. **Resultados:** tablas y figuras del paso 6.
5. **Discusión:** qué aporta cada componente, limitaciones (un solo cultivar, un solo laboratorio, definición de fin de vida).
6. **Conclusiones.**
7. **Disponibilidad de datos y código:** sube el notebook a GitHub y cítalo.

**Herramientas:** Overleaf con la plantilla de la revista y Zotero para las referencias.

**Revistas posibles:** *Smart Agricultural Technology*, *Computers and Electronics in Agriculture*, *Postharvest Biology and Technology*, *Foods* (MDPI), *Applied Sciences* (MDPI). Revisa el formato y el costo de publicación (APC) de cada una.

**Antes de enviar:**
- Busca "Hass avocado ripening deep learning" en Scopus, ScienceDirect, IEEE Xplore y Google Scholar por si hay trabajos nuevos.
- **Verifica tú mismo cada cita**, en especial el preprint de arXiv de 2026: abre el PDF y confirma autores, números y limitaciones antes de citarlo.
- Cita el dataset con su DOI: 10.17632/3xd9n945v8.1.

## Cronograma sugerido

| Semana | Tarea |
|---|---|
| 1 | Pasos 1–4, primera pasada rápida con ResNet-18 |
| 2–3 | Pasada completa de 5 folds + LOCO |
| 4 | Análisis estadístico y figuras |
| 5–6 | Redacción del borrador |
| 7 | Revisión con tu asesor, verificación de citas, envío |
