# Análisis de la versión revisada

Todos los scripts usan la misma semilla (42) y las mismas particiones por fruta que `palta_hass.ipynb`.
Ejecutar desde esta carpeta, después de `palta_hass.ipynb` (que deja `resultados/` y `cache256/`).

| Orden | Script | Qué hace | Observación del revisor |
|---|---|---|---|
| 0 | `datos.py`, `aug.py`, `seg.py` | Datos, particiones, transformaciones y segmentación del fruto | 3.21, 3.24 |
| 1 | `r1_estadio.py` | Bootstrap agrupado y permutación por fruta, métricas por clase, manifiestos de partición | 3.1, 3.4, 3.5, 3.14, 3.22, 3.23, 3.24 |
| 2 | `empacar.py` y `r3_run.py` | Curvas por época, semillas, 24 épocas y ResNet-18 en LOCO | 3.7, 3.10 |
| 3 | `r2_rsl.py 4` y `r2_rsl.py 5` | Vida útil (E4 y E5) guardando cada predicción | 3.2, 3.11, 3.12 |
| 4 | `r5_rasgos.py` | CNN congelada frente a ajustada; vida útil con otros descriptores | 3.9, 3.10 |
| 5 | `r2b_analisis.py 4` y `r2b_analisis.py 5` | IC95 % por fruta, pruebas pareadas, índice C, calibración, conformal | 3.2, 3.3, 3.4, 3.13, 3.15, 3.18, 3.19, 3.23 |
| 6 | `r4_color.py` | Sensibilidad del color al recorte, encuadre y segmentación | 3.21 |
| 7 | `r6_cam.py` | Grad-CAM cuantificado y prueba de oclusión | 3.20 |
| 8 | `r7_fusion.py` | Estadio con una o dos vistas y condición, prueba pareada por fruta | 3.18 |
| 9 | `figuras.py`, `r8_figcam.py` | Figuras del artículo | – |

`manifiestos/manifiesto_frutas.csv` y `manifiestos/manifiesto_imagenes.csv` indican la partición de cada fruta y de cada imagen.
