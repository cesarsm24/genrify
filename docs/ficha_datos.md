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

Se usa una división filtrada y por artista, de modo que ningún fragmento repetido ni ningún artista aparece en dos particiones. Todos los trozos de un fragmento van a la misma partición.

| Partición | Fragmentos | Uso |
|---|---|---|
| Entrenamiento | Por verificar | Ajustar los pesos |
| Validación | Por verificar | Elegir modelo e hiperparámetros |
| Test | Por verificar | Una sola evaluación final |

La referencia exacta de la división filtrada y su número de fragmentos se comprueban antes de usarla. La división fija queda guardada en el repositorio.

## Preprocesado

1. Carga del audio y remuestreo a la frecuencia de cada modelo (22.050 Hz para la CNN propia y ResNet-18, 32 kHz para CNN14).
2. Corte en trozos de pocos segundos con solape.
3. Espectrograma mel en escala logarítmica, con los parámetros fijados en `configs/`.

## Límites para las conclusiones

- Diez géneros occidentales y nada más. Reggaetón, electrónica, trap o flamenco no existen para el modelo.
- Grabaciones de una época concreta, así que la producción musical actual puede sonar distinta.
- Pocos ejemplos por género, por lo que las diferencias pequeñas entre modelos pueden deberse al azar.

## Referencias

- G. Tzanetakis y P. Cook. *Musical genre classification of audio signals*. IEEE Transactions on Speech and Audio Processing, 2002.
- B. L. Sturm. *The GTZAN dataset: its contents, its faults, their effects on evaluation, and the future use*. 2013. Lugar de publicación por verificar.
