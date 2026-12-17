# 5. Experimentos

Este capítulo recoge E1 a E5, todos medidos en validación. Cada sección responde a la pregunta de su experimento y termina con la configuración que pasa al siguiente. El detalle, con todas las salidas, está en los notebooks 02 a 04 de [`notebooks/`](../notebooks/).

## 5.1. E1 a E3, de cero a transfer learning

<!-- tabla:e1_e3 -->

| Experimento | Modelo | Parámetros | Entrenables | Accuracy por canción | F1 macro |
|---|---|---:|---:|---:|---:|
| E1 | CNN propia | 390.890 | 390.890 | 68,5 ± 2,2 % | 67,3 ± 2,3 % |
| E2 | ResNet-18 congelada | 11.181.642 | 5.130 | 66,5 ± 1,3 % | 64,9 ± 1,3 % |
| E2 | ResNet-18 con ajuste fino | 11.181.642 | 11.181.642 | 68,9 ± 1,6 % | 67,9 ± 1,8 % |
| E3 | CNN14 congelada | 79.694.282 | 20.490 | **77,8 ± 0,8 %** | **77,4 ± 0,8 %** |
| E3 | CNN14 con ajuste fino | 79.694.282 | 79.694.282 | 76,1 ± 1,0 % | 75,7 ± 0,8 % |

<!-- /tabla:e1_e3 -->

<p align="center"><em>Tabla 5.1. E1 a E3 en validación, como media ± desviación típica de tres semillas.</em></p>

### E1. CNN propia desde cero

La CNN propia llega a un 68,5 ± 2,2 % de accuracy por canción. Es la referencia del resto de experimentos.

Las curvas muestran un sobreajuste claro. Desde la época 13 o 14 la accuracy de entrenamiento por trozo supera el 99 %, mientras que la de validación por trozo acaba en torno al 62 %. Al final la pérdida de validación es unas nueve veces la de entrenamiento.

<p align="center">
  <img src="../figuras/e1_curvas.png" alt="Curvas de aprendizaje de E1" width="860">
</p>
<p align="center"><em>Figura 5.1. Pérdida y accuracy de E1 en la primera semilla. La línea vertical marca la época elegida.</em></p>

La validación es ruidosa. Mientras la tasa de aprendizaje es alta, la accuracy por canción cambia hasta 21 puntos entre épocas seguidas. En las cinco últimas épocas, con la tasa casi a cero, las tres semillas se estabilizan en un 65,3 % de media. La diferencia con el 68,5 % de las épocas elegidas mide cuánto favorece el ruido a la selección de la mejor época.

Por géneros, clásica, metal y hip-hop superan el 94 % de recall. Country es el más difícil, con un 22 %, y se reparte entre rock, disco y jazz.

### E2. ResNet-18 de ImageNet

El ajuste fino de la ResNet-18 llega a un 68,9 ± 1,6 % y la variante congelada a un 66,5 ± 1,3 %. El ajuste fino supera a E1 en 0,4 puntos, menos que la desviación entre semillas, así que las dos quedan empatadas.

Partir de ImageNet acelera el aprendizaje pero no mejora el resultado final. En la primera época el ajuste fino ya está en un 61,6 % y E1 en un 48,4 %, pero hacia la época 17 las curvas se juntan. Cada variante se queda corta por un motivo distinto:

- **Congelada.** Solo entrena 5.130 parámetros sobre características de fotos, y la accuracy de entrenamiento se estanca en torno al 76 %.
- **Ajuste fino.** Entrena los 11,2 millones y supera el 99 % de entrenamiento desde la época 3. Es el sobreajuste de E1, unas diez épocas antes.

### E3. CNN14 de AudioSet

CNN14 congelada llega a un **77,8 ± 0,8 %** y supera en 8,9 puntos al ajuste fino de la ResNet-18 y en 9,3 a E1, una diferencia muy superior a la desviación entre semillas. Las características de AudioSet sirven para GTZAN y las de ImageNet apenas.

<p align="center">
  <img src="../figuras/e2_e3_curvas.png" alt="Curvas de aprendizaje de E1, E2 y E3" width="860">
</p>
<p align="center"><em>Figura 5.2. Accuracy por canción en validación (izquierda) y por trozo en entrenamiento (derecha), como media de tres semillas.</em></p>

Con la red congelada se entrenan 20.490 de sus 79,7 millones de parámetros. Ya en la primera época la validación está en un 73,4 %, y la accuracy de entrenamiento por trozo se queda en torno al 83 %, lejos del sobreajuste de E1 y E2. Elegir la mejor época suma solo 1,1 puntos a la media de las cinco últimas, frente a unos 3 en E1.

El ajuste fino de CNN14 se queda en un 76,1 ± 1,0 %. Alcanza su máximo en la primera época en dos semillas y después empeora hasta un 71,2 % en las cinco últimas, mientras la accuracy de entrenamiento llega casi al 100 %. Con 442 canciones, reentrenar 79,7 millones de parámetros ajusta la red a esas canciones y probablemente borra parte de lo aprendido en AudioSet.

<p align="center">
  <img src="../figuras/e2_e3_recall_genero.png" alt="Recall por género de E1, E2 y E3" width="620">
</p>
<p align="center"><em>Figura 5.3. Recall de cada género en validación, como media de tres semillas.</em></p>

Por géneros, CNN14 congelada mejora sobre todo jazz (90 % frente al 76 % de E1), blues (78 % frente al 55 %) y pop (77 % frente al 51 %), y reconoce todas las canciones de clásica, hip-hop y metal. Rock y country siguen siendo los más difíciles.

El artículo de PANNs da en GTZAN cifras más altas, pero con validación cruzada sobre el conjunto sin filtrar, que reparte canciones del mismo artista entre entrenamiento y prueba. No son comparables con las de la división filtrada.

> [!NOTE]
> **Pasa a E4.** CNN14 congelada. Es la mejor, apenas sobreajusta y cada época tarda unos 35 s en una Tesla T4, así que permite estudiar varios hiperparámetros con poco coste.

## 5.2. E4, hiperparámetros

E4 parte de CNN14 congelada y estudia tres factores, cambiando un solo valor cada vez.

<!-- tabla:e4 -->

| Factor | Valor | Accuracy por canción | F1 macro | Diferencia (puntos) |
|---|---|---:|---:|---:|
| Tasa de aprendizaje | 0,0001 | 75,0 ± 0,3 % | 74,5 ± 0,4 % | -2,9 |
| Tasa de aprendizaje | 0,001 | 77,8 ± 0,8 % | 77,4 ± 0,8 % | partida |
| Tasa de aprendizaje | 0,01 | 78,5 ± 0,8 % | 77,8 ± 0,9 % | +0,7 |
| Duración del trozo | 3 s | 77,8 ± 0,8 % | 77,4 ± 0,8 % | partida |
| Duración del trozo | 5 s | 78,5 ± 0,8 % | 78,0 ± 0,9 % | +0,7 |
| Duración del trozo | 10 s | 77,5 ± 0,6 % | 77,1 ± 0,6 % | -0,3 |
| Dropout | 0,2 | **78,9 ± 0,8 %** | **78,2 ± 0,9 %** | +1,0 |
| Dropout | 0,5 | 77,8 ± 0,8 % | 77,4 ± 0,8 % | partida |
| Dropout | 0,7 | 77,3 ± 0,8 % | 76,8 ± 0,7 % | -0,5 |

<!-- /tabla:e4 -->

<p align="center"><em>Tabla 5.2. Variantes de E4 en validación. La diferencia se mide respecto a la configuración de partida.</em></p>

<p align="center">
  <img src="../figuras/e4_ajustes.png" alt="Efecto de cada factor de E4" width="860">
</p>
<p align="center"><em>Figura 5.4. Accuracy por canción de cada valor de los tres factores, con la desviación entre semillas. La configuración de partida va en tinta y la banda gris abarca su media ± desviación.</em></p>

Ninguna variante supera a la de partida por más de la desviación combinada, así que E4 se queda con la configuración de E3.

- **Tasa de aprendizaje.** Es el único factor con un efecto claro, y solo cuando baja. Con 0,0001 la red aprende más despacio y el decaimiento coseno reduce la tasa antes de que converja, con 2,9 puntos menos. Con 0,01 la media sube 0,7 puntos, pero la curva oscila el doble y en las cinco últimas épocas queda igual que la partida.
- **Duración del trozo.** Con trozos de 5 y 10 s mejora la accuracy de cada trozo en las cinco últimas épocas, del 70,5 % al 72,8 y al 73,4 %, pero al votar por canción la ventaja casi desaparece. Probablemente cada canción tiene menos trozos y el voto corrige menos errores.
- **Dropout del embedding.** Con 0,2 se obtiene la media más alta de E4, con una ganancia de 1,0 puntos a menos de una décima del umbral de 1,1. Con 0,7 la red se queda corta.

El dropout de 0,2 y los trozos de 5 s mejoran a la partida tanto en la mejor época como en las cinco últimas, en una o dos canciones de 197. Con tres semillas no se distinguen del ruido, así que no se adoptan y quedan anotados para un ajuste posterior.

> [!NOTE]
> **Pasa a E5.** La configuración de E3 sin cambios. Ninguna variante congelada pasa del 88 % de accuracy de entrenamiento, así que la red congelada tiene poco sobreajuste que corregir.

## 5.3. E5, data augmentation

E5 prueba tres técnicas que solo se aplican a los trozos de entrenamiento. Validación y test se leen siempre sin cambios.

| Técnica | Qué hace | Valores |
|---|---|---|
| Recorte aleatorio | Cada trozo empieza en una columna al azar de su fragmento | Trozos de 3 s |
| SpecAugment (Park et al., 2019) | Tapa franjas de tiempo y de bandas mel con la media del trozo | Dos franjas de hasta 64 columnas y dos de hasta 8 bandas |
| Mixup (Zhang et al., 2018) | Mezcla cada lote con una permutación de sí mismo y combina las dos etiquetas en la pérdida | Proporción de una Beta(1, 1) |

<p align="center"><em>Tabla 5.3. Técnicas de E5. Los valores de SpecAugment y mixup son los del código original de PANNs.</em></p>

<p align="center">
  <img src="../figuras/e5_aumentos.png" alt="Un trozo de blues con cada técnica de data augmentation" width="760">
</p>
<p align="center"><em>Figura 5.5. Un mismo trozo de blues de entrenamiento con cada técnica.</em></p>

Cada técnica se prueba por separado sobre la red congelada y después las tres juntas. Como la red congelada apenas sobreajusta, las tres juntas se prueban también con el ajuste fino de E3, que sí lo hacía.

<!-- tabla:e5 -->

| Red | Técnica | Accuracy por canción | F1 macro | Diferencia (puntos) |
|---|---|---:|---:|---:|
| Congelada | Ninguna | 77,8 ± 0,8 % | 77,4 ± 0,8 % | partida |
| Congelada | Recorte aleatorio | 78,3 ± 0,6 % | **78,0 ± 0,6 %** | +0,5 |
| Congelada | SpecAugment | 78,5 ± 0,3 % | 77,9 ± 0,4 % | +0,7 |
| Congelada | Mixup | 77,7 ± 0,5 % | 77,0 ± 0,5 % | -0,2 |
| Congelada | Las tres | **78,7 ± 0,0 %** | 77,9 ± 0,4 % | +0,8 |
| Ajuste fino | Ninguna | 76,1 ± 1,0 % | 75,7 ± 0,8 % | partida |
| Ajuste fino | Las tres | 76,7 ± 0,9 % | 75,9 ± 1,1 % | +0,5 |

<!-- /tabla:e5 -->

<p align="center"><em>Tabla 5.4. Variantes de E5 en validación. Cada red se compara con su versión sin data augmentation.</em></p>

Solo las tres técnicas juntas sobre la red congelada pasan la regla, con 0,85 puntos de ganancia frente a un umbral de 0,77. Las tres semillas aciertan las mismas 155 canciones de 197, de ahí la desviación nula. La ganancia equivale a menos de dos canciones, y en las cinco últimas épocas la diferencia con la red sin aumentos es de 0,2 puntos.

Por separado, ninguna técnica llega al umbral. SpecAugment se queda más cerca y mixup baja la media. Las técnicas sí endurecen el entrenamiento, con una accuracy de entrenamiento por trozo que baja del 83,4 % al 55,5 % con las tres juntas, y la validación no empeora con ninguna.

En el ajuste fino las tres técnicas frenan el sobreajuste, con la accuracy de entrenamiento del 100 % al 74,0 %, pero la validación solo sube 0,5 puntos. Con 442 canciones, ajustar todas las capas de CNN14 sigue sin compensar.

> [!NOTE]
> **Pasa a E6.** CNN14 congelada con recorte aleatorio, SpecAugment y mixup (`configs/e5_frozen_all.yaml`).

## 5.4. Resumen en validación

<!-- tabla:validacion -->

| Experimento | Configuración | Accuracy por canción | F1 macro |
|---|---|---:|---:|
| E1 | CNN propia | 68,5 ± 2,2 % | 67,3 ± 2,3 % |
| E2 | ResNet-18 congelada | 66,5 ± 1,3 % | 64,9 ± 1,3 % |
| E2 | ResNet-18 con ajuste fino | 68,9 ± 1,6 % | 67,9 ± 1,8 % |
| E3 | CNN14 congelada | 77,8 ± 0,8 % | 77,4 ± 0,8 % |
| E3 | CNN14 con ajuste fino | 76,1 ± 1,0 % | 75,7 ± 0,8 % |
| E4 | CNN14 congelada, tasa de aprendizaje 0,0001 | 75,0 ± 0,3 % | 74,5 ± 0,4 % |
| E4 | CNN14 congelada, tasa de aprendizaje 0,01 | 78,5 ± 0,8 % | 77,8 ± 0,9 % |
| E4 | CNN14 congelada, trozos de 5 s | 78,5 ± 0,8 % | 78,0 ± 0,9 % |
| E4 | CNN14 congelada, trozos de 10 s | 77,5 ± 0,6 % | 77,1 ± 0,6 % |
| E4 | CNN14 congelada, dropout 0,2 | **78,9 ± 0,8 %** | **78,2 ± 0,9 %** |
| E4 | CNN14 congelada, dropout 0,7 | 77,3 ± 0,8 % | 76,8 ± 0,7 % |
| E5 | CNN14 congelada, recorte aleatorio | 78,3 ± 0,6 % | 78,0 ± 0,6 % |
| E5 | CNN14 congelada, SpecAugment | 78,5 ± 0,3 % | 77,9 ± 0,4 % |
| E5 | CNN14 congelada, mixup | 77,7 ± 0,5 % | 77,0 ± 0,5 % |
| E5 | CNN14 congelada, las tres técnicas | 78,7 ± 0,0 % | 77,9 ± 0,4 % |
| E5 | CNN14 con ajuste fino, las tres técnicas | 76,7 ± 0,9 % | 75,9 ± 1,1 % |

<!-- /tabla:validacion -->

<p align="center"><em>Tabla 5.5. Todas las configuraciones de E1 a E5 en validación.</em></p>

La mejor media de la tabla es la del dropout de 0,2, pero no pasa la regla de decisión frente a su partida. La configuración elegida es la que sí la pasa, y es la única que se evalúa en test.

---

<p align="center">
  <a href="04_arquitecturas.md">← 4. Arquitecturas</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="06_evaluacion.md">6. Evaluación →</a>
</p>
