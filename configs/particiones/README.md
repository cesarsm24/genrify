# configs/particiones

Divisiones fijas de GTZAN en entrenamiento, validación y test. Cada carpeta tiene `train.txt`, `valid.txt` y `test.txt`, con una línea por fragmento y su ruta relativa a `datos/gtzan/genres/`. Se leen con `genrify.data.gtzan.read_split()`.

## gtzan_filtrada

División filtrada de C. Kereliuk, B. L. Sturm y J. Larsen, *Deep learning and music adversaries*, IEEE Transactions on Multimedia 17(11), 2059-2071, 2015.

| Partición | Fragmentos |
|---|---|
| Entrenamiento | 443 |
| Validación | 197 |
| Test | 290 |

- Quita 70 fragmentos de GTZAN (réplicas exactas, réplicas de la misma grabación y fragmentos distorsionados).
- Ningún artista aparece en dos particiones.
- `jazz.00054.wav` está en entrenamiento y no se puede leer. `read_split()` lo quita por defecto (constante `CORRUPT_CLIPS` de `data/gtzan.py`), así que entrenamiento queda con 442. Con `skip_corrupt=False` se obtienen las listas originales.

Las listas se copiaron sin cambios de `gtzan/*_filtered.txt` en el repositorio [coreyker/dnn-mgr](https://github.com/coreyker/dnn-mgr), commit `bdad579ea6cb37b665ea6019fe1026a6ce20cbc7`. `tests/test_split.py` comprueba su tamaño y que las particiones no se solapan.
