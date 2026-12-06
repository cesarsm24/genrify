# Ficha de datos: GTZAN

Descripción del conjunto de datos que usa Genrify. Sirve de base para la sección de datos de la memoria. Las cifras marcadas como «por verificar» se comprueban en la fuente antes de citarlas. Las del audio se comprobaron el 6 de diciembre de 2026 sobre la copia descargada.

## Resumen

| Dato | Valor | Estado |
|---|---|---|
| Nombre | GTZAN Genre Collection | |
| Autoría | G. Tzanetakis y P. Cook | Comprobado (artículo de 2002) |
| Publicación | *Musical genre classification of audio signals*, IEEE Transactions on Speech and Audio Processing, 2002 | Comprobado |
| Contenido | 1.000 fragmentos, 100 por género. 999 se pueden leer | Comprobado al descargar |
| Duración | Entre 29,9 y 30,6 segundos. 953 duran 30,0 segundos | Comprobado al descargar |
| Géneros | blues, classical, country, disco, hiphop, jazz, metal, pop, reggae y rock | Comprobado al descargar |
| Formato | WAV mono, PCM de 16 bits a 22.050 Hz | Comprobado al descargar |
| Licencia | Sin licencia explícita. Uso académico habitual | Comprobado que ninguna copia la indica |
| Fuente de descarga | Hugging Face, `marsyas/gtzan`, revisión `d2146561`, archivo `genres.tar.gz` de 1,23 GB con SHA-256 fijado | Comprobado |

## Para qué se usa

Es el conjunto de referencia en clasificación de géneros musicales. Su tamaño pequeño permite entrenar en un portátil y comparar con muchos trabajos publicados, y a la vez justifica el uso de transfer learning.

## Defectos conocidos

`jazz.00054.wav` está dañado y no se puede leer, tanto en la copia de Hugging Face como en la de Kaggle. El código de descarga lo detecta y lo deja fuera, así que jazz se queda con 99 fragmentos útiles.

B. L. Sturm analizó GTZAN en 2013 y documentó varios problemas que afectan a la evaluación:

- Fragmentos repetidos, a veces exactos y a veces del mismo tema con otra grabación.
- Etiquetas dudosas o erróneas en algunos fragmentos.
- Muchos fragmentos del mismo artista dentro de un género.
- Algunos fragmentos con distorsión o problemas de grabación.

Con una división aleatoria, fragmentos casi iguales o del mismo artista caen a la vez en entrenamiento y en test, y la precisión sale inflada.

## División usada

Se usa la división filtrada de Kereliuk, Sturm y Larsen (2015). Quita 70 fragmentos (réplicas exactas, réplicas de la misma grabación y fragmentos distorsionados) y reparte el resto de forma que ningún artista aparece en dos particiones. Todos los trozos de un fragmento van a la misma partición.

| Partición | Fragmentos | Uso |
|---|---|---|
| Entrenamiento | 443 (442 legibles) | Ajustar los pesos |
| Validación | 197 | Elegir modelo e hiperparámetros |
| Test | 290 | Una sola evaluación final |

Las listas están en `configs/particiones/gtzan_filtrada/`, copiadas sin cambios del repositorio de los autores. `jazz.00054.wav` está en entrenamiento y no se puede leer. El código lo quita al leer la división (`CORRUPT_CLIPS` en `data/gtzan.py`), así que esa partición se queda con 442 fragmentos. Comprobado el 6 de diciembre de 2026.

## Preprocesado

1. Carga del audio en mono y remuestreo a la frecuencia de cada modelo (22.050 Hz para la CNN propia y ResNet-18, 32 kHz para CNN14).
2. Espectrograma mel del fragmento completo en decibelios, con el máximo de cada fragmento en 0 dB y un rango de 80 dB. Con los parámetros de `base.yaml` un fragmento de 30 s da 128 bandas y 1.292 columnas.
3. Corte en trozos de 129 columnas (unos 3 s) con la mitad de solape. Cada fragmento da 19 trozos y lo que sobra al final se descarta.
4. Normalización con la media y la desviación típica de entrenamiento (−42,8 y 15,7 dB), aplicadas también a validación y test.

| Partición | Fragmentos | Trozos |
|---|---|---|
| Entrenamiento | 442 | 8.398 |
| Validación | 197 | 3.743 |
| Test | 290 | 5.510 |

## Límites para las conclusiones

- Diez géneros occidentales y nada más. Reggaetón, electrónica, trap o flamenco no existen para el modelo.
- Grabaciones de una época concreta, así que la producción musical actual puede sonar distinta.
- Pocos ejemplos por género, por lo que las diferencias pequeñas entre modelos pueden deberse al azar.

## Referencias

- C. Kereliuk, B. L. Sturm y J. Larsen. *Deep learning and music adversaries*. IEEE Transactions on Multimedia, 17(11), 2059-2071, 2015. DOI 10.1109/TMM.2015.2478068.

- G. Tzanetakis y P. Cook. *Musical genre classification of audio signals*. IEEE Transactions on Speech and Audio Processing, 2002.
- B. L. Sturm. *The GTZAN dataset: its contents, its faults, their effects on evaluation, and the future use*. 2013. Lugar de publicación por verificar.
