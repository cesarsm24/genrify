# resultados

Métricas de cada experimento en CSV, generadas por el código. Son ligeras y se versionan, para que los resultados queden en el historial.

- Cada archivo empieza por el identificador del experimento (`e1_`, `e2_`...).
- `resumen.csv` reúne todos los modelos con columnas fijas: `experiment`, `model`, `variant`, `split`, `accuracy`, `f1_macro`, `epochs`, `seed`, `config` y `commit`.
- Separador coma, punto decimal, UTF-8 y nombres de columna en minúsculas sin tildes.
- Métricas entre 0 y 1 con cuatro decimales. El redondeo a porcentaje se hace solo al generar las tablas con `genrify.tables`.

El formato completo está en `docs/identidad_visual.md`.
