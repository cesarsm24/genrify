# resultados

Métricas de cada experimento en CSV, generadas por el código. Son ligeras y se versionan, para que los resultados queden en el historial.

- Cada archivo empieza por el identificador del experimento (`e1_`, `e2_`...). El historial por época de cada ejecución lleva la semilla al final (`e1_simple_cnn_s42.csv`).
- La evaluación de unos pesos en una partición (`uv run genrify evaluate`) guarda la probabilidad de cada género para cada canción, con la partición al final (`e5_frozen_all_s42_test.csv`). Tiene las columnas `clip`, `genre`, `predicted` y una por género.
- `resumen.csv` reúne todos los modelos con columnas fijas: `experiment`, `model`, `variant`, `split`, `accuracy`, `f1_macro`, `epochs`, `seed`, `config` y `commit`. Hay una fila por configuración, partición y semilla, y `genrify.tables.seed_summary` las resume en media y desviación típica.
- Separador coma, punto decimal, UTF-8 y nombres de columna en minúsculas sin tildes.
- Métricas entre 0 y 1 con cuatro decimales. El redondeo a porcentaje se hace solo al generar las tablas con `genrify.tables`.

El formato completo está en `docs/identidad_visual.md`.
