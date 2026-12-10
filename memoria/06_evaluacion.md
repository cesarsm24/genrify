# 6. Evaluación en test

E6 pasa el test una sola vez a la configuración elegida en validación, CNN14 congelada con recorte aleatorio, SpecAugment y mixup. Se evalúan los modelos de las tres semillas por separado y se da la media y la desviación típica, como en validación. El código y todas las salidas están en [`notebooks/05_e6_evaluacion.ipynb`](../notebooks/05_e6_evaluacion.ipynb).

## 6.1. Resultado global

<!-- tabla:e6 -->

| Partición | Canciones | Accuracy por canción | F1 macro |
|---|---|---:|---:|
| Validación | 197 | 78,7 ± 0,0 % | 77,9 ± 0,4 % |
| Test | 290 | **80,7 ± 0,7 %** | **80,2 ± 0,8 %** |

<!-- /tabla:e6 -->

<p align="center"><em>Tabla 6.1. Configuración elegida en validación y en test.</em></p>

En test la red obtiene un **80,7 ± 0,7 %** de accuracy por canción y un F1 macro de 80,2 ± 0,8 %. Las tres semillas aciertan 236, 234 y 232 canciones de 290.

La cifra de test sale dos puntos por encima de la de validación, así que no se ve el sesgo optimista que se esperaba al elegir la mejor época en validación. Tampoco se puede descartar. Con 290 canciones el error típico de una accuracy del 80 % ronda los 2,3 puntos, y con las 197 de validación los 2,9. Dos particiones con artistas distintos pueden diferir en dos puntos sin que cambie nada en el modelo.

## 6.2. Métricas por género

<!-- tabla:e6_generos -->

| Género | Precision | Recall | F1 |
|---|---:|---:|---:|
| Clásica | **95,0 ± 3,3 %** | **100,0 ± 0,0 %** | **97,4 ± 1,7 %** |
| Jazz | 92,9 ± 0,1 % | 97,5 ± 2,1 % | 95,2 ± 1,1 % |
| Metal | 86,8 ± 1,5 % | 88,9 ± 3,7 % | 87,8 ± 1,3 % |
| Hip-hop | 85,2 ± 0,0 % | 85,2 ± 0,0 % | 85,2 ± 0,0 % |
| Blues | 70,2 ± 1,9 % | 93,5 ± 3,2 % | 80,2 ± 0,3 % |
| Disco | 70,0 ± 4,2 % | 93,1 ± 3,4 % | 79,9 ± 2,3 % |
| Pop | 79,4 ± 3,1 % | 72,2 ± 1,9 % | 75,6 ± 1,4 % |
| Country | 83,5 ± 2,8 % | 66,7 ± 3,3 % | 74,1 ± 1,0 % |
| Reggae | 74,4 ± 6,7 % | 69,2 ± 0,0 % | 71,6 ± 3,2 % |
| Rock | 75,8 ± 5,9 % | 43,8 ± 5,4 % | 55,1 ± 2,7 % |

<!-- /tabla:e6_generos -->

<p align="center"><em>Tabla 6.2. Precision, recall y F1 de cada género en test, de mayor a menor F1.</em></p>

Los géneros se agrupan en tres niveles:

- **Clásica, jazz, metal y hip-hop** superan el 85 % de F1. En clásica la red acierta las 31 canciones con las tres semillas.
- **Blues y disco** tienen un recall del 93 %, pero una precision del 70 %, porque reciben muchas canciones de otros géneros.
- **Pop, country, reggae y rock** se quedan por debajo del 76 % de F1. Rock es el que más falla, con un recall del 43,8 %. De sus 32 canciones, cada semilla acierta 14 de media.

## 6.3. Confusiones

<p align="center">
  <img src="../figuras/e6_confusion.png" alt="Matriz de confusión en test" width="620">
</p>
<p align="center"><em>Figura 6.1. Matriz de confusión en test, sumando las tres semillas y en porcentaje de cada género real. Cada fila suma 100.</em></p>

<!-- tabla:e6_confusiones -->

| Género real | Género predicho | Canciones | % del género real |
|---|---|---:|---:|
| Rock | Blues | 22 | 22,9 % |
| Pop | Disco | 17 | 18,9 % |
| Rock | Metal | 11 | 11,5 % |
| Country | Blues | 10 | 11,1 % |
| Reggae | Hip-hop | 9 | 11,5 % |
| Rock | Reggae | 8 | 8,3 % |
| Country | Pop | 7 | 7,8 % |
| Country | Disco | 6 | 6,7 % |

<!-- /tabla:e6_confusiones -->

<p align="center"><em>Tabla 6.3. Las ocho confusiones más frecuentes, contando las canciones de las tres semillas.</em></p>

El rock se va a blues en un 22,9 % de los casos y a metal en un 11,5 %. Una posible explicación es que comparte con ellos las guitarras eléctricas y la estructura de banda, algo que E7 mira con Grad-CAM. El pop se va a disco, el country a blues y el reggae a hip-hop. Son pares cercanos en instrumentación o en ritmo.

## 6.4. Curvas ROC

<p align="center">
  <img src="../figuras/e6_roc.png" alt="Curvas ROC por género en test" width="620">
</p>
<p align="center"><em>Figura 6.2. Curva ROC de cada género frente al resto, con el área bajo la curva (AUC) entre paréntesis.</em></p>

La red ordena bien las canciones aunque no siempre acierte el género. El AUC va de 0,925 en rock a 1,000 en clásica. En rock eso quiere decir que una canción de rock recibe más probabilidad de rock que una de otro género en el 92,5 % de los pares, aunque esa probabilidad rara vez sea la más alta de las diez. Con un umbral propio para cada género el recall de rock podría subir, pero ese umbral habría que fijarlo en validación y no en test.

## 6.5. Errores que no dependen de la semilla

Hay 49 canciones que fallan las tres semillas, un 17 % del test. En 41 de ellas las tres eligen además el mismo género equivocado. Como CNN14 está congelada, las tres semillas usan el mismo embedding y solo cambia la capa nueva, así que estos errores vienen de lo que CNN14 extrae del audio y no del azar del entrenamiento.

La mitad del rock está en esa lista (16 de 32 canciones), junto con 9 de country, 8 de reggae y 8 de pop. Las de rock aparecen en bloques de números seguidos, y en GTZAN los números seguidos suelen ser del mismo artista o disco. Con la división por artista, un artista de rock que suena a blues puede caer entero en test. Esas canciones son las que se miran con Grad-CAM en el [capítulo 7](07_explicabilidad.md).

---

<p align="center">
  <a href="05_experimentos.md">← 5. Experimentos</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="07_explicabilidad.md">7. Explicabilidad →</a>
</p>
