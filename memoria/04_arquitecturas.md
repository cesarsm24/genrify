# 4. Arquitecturas

Se comparan tres redes convolucionales. La primera se entrena desde cero y sirve de referencia. Las otras dos vienen preentrenadas, una con fotos y otra con sonidos, y se adaptan a GTZAN con transfer learning. El código de las tres está en [`src/genrify/models/`](../src/genrify/models/).

## 4.1. CNN propia (E1)

Una red pequeña pensada para espectrogramas de 128 x 129 y para entrenarse en el portátil.

- Cuatro bloques de convolución 3 x 3, normalización por lotes, ReLU y max pooling.
- Cada bloque reduce el tamaño a la mitad y duplica los canales, de 32 a 256.
- Un pooling global deja un vector de 256 valores.
- Una capa lineal con dropout de 0,3 da la puntuación de cada género.

Tiene 390.890 parámetros, todos entrenables. No sabe nada del sonido al empezar, así que mide cuánto se puede aprender solo con las 442 canciones de entrenamiento.

## 4.2. ResNet-18 de ImageNet (E2)

La ResNet-18 de He et al. (2016) encadena bloques residuales, en los que la entrada de cada bloque se suma a su salida, y termina en un pooling global. Se usan los pesos de torchvision entrenados con ImageNet.

Para adaptarla se hacen dos cambios:

- Su última capa, de 1.000 clases de ImageNet, se sustituye por una con dropout de 0,3, como en E1, y una salida por género.
- El espectrograma tiene un canal y la red espera tres, así que se repite en los tres.

Recibe el mismo espectrograma que la CNN propia. Tiene 11,2 millones de parámetros.

## 4.3. CNN14 de AudioSet (E3)

CNN14 forma parte de PANNs, las redes de audio preentrenadas de Kong et al. (2020). Se entrenó con AudioSet, una colección de fragmentos de vídeos de YouTube etiquetados con 527 clases de sonido, entre ellas instrumentos, voces y estilos musicales. Sus pesos se descargan de Zenodo y su arquitectura se reescribe en [`cnn14.py`](../src/genrify/models/cnn14.py) a partir del código original.

- Seis bloques de dos convoluciones 3 x 3 con normalización por lotes, de 64 a 2.048 canales.
- Un pooling global y una capa densa que dan un embedding de 2.048 valores.
- Su capa de 527 clases se sustituye por una con una salida por género, con dropout de 0,5 sobre el embedding.

CNN14 impone su propia entrada, la del código original, con audio a 32 kHz, 64 bandas mel y escala absoluta en dB. Su primera capa normaliza exactamente esas 64 bandas con la estadística de AudioSet, así que cualquier otra entrada la confundiría. Tiene 79,7 millones de parámetros.

## 4.4. Red congelada y ajuste fino

Las dos redes preentrenadas se prueban de dos formas, como en el Tema 4 de la asignatura.

```mermaid
flowchart LR
    subgraph C["Red congelada"]
        direction LR
        C1["Capas<br/>preentrenadas<br/>(fijas)"] --> C2["Capa nueva<br/>de 10 géneros<br/>(se entrena)"]
    end
    subgraph F["Ajuste fino"]
        direction LR
        F1["Capas<br/>preentrenadas<br/>(se entrenan)"] --> F2["Capa nueva<br/>de 10 géneros<br/>(se entrena)"]
    end

    classDef fixed fill:#f6f8fa,stroke:#57606a,color:#57606a
    classDef train fill:#16182d,stroke:#16182d,color:#ffffff
    class C1 fixed
    class C2,F1,F2 train
```

<p align="center"><em>Figura 4.1. Qué parte de la red se entrena en cada variante.</em></p>

- **Congelada.** Solo se entrena la capa nueva y el resto actúa como extractor de características fijo. La normalización por lotes también queda fija con la estadística de su preentrenamiento.
- **Ajuste fino.** Se entrenan todas las capas, con una tasa de aprendizaje diez veces menor para no borrar de golpe lo aprendido.

| Modelo | Preentrenamiento | Entrada | Parámetros | Entrenables congelada |
|---|---|---|---:|---:|
| CNN propia | Ninguno | 128 bandas a 22.050 Hz | 390.890 | Toda la red |
| ResNet-18 | ImageNet (fotos) | 128 bandas a 22.050 Hz, repetidas en tres canales | 11.181.642 | 5.130 |
| CNN14 | AudioSet (sonidos) | 64 bandas a 32 kHz | 79.694.282 | 20.490 |

<p align="center"><em>Tabla 4.1. Las tres arquitecturas. La cuenta de parámetros sale del notebook 03.</em></p>

La pregunta de fondo es qué conocimiento previo se transfiere mejor a los espectrogramas. Una foto y un espectrograma son las dos imágenes, pero sus bordes, texturas y formas no significan lo mismo. AudioSet, en cambio, contiene los mismos instrumentos y voces que GTZAN.

---

<p align="center">
  <a href="03_metodo.md">← 3. Método</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="05_experimentos.md">5. Experimentos →</a>
</p>
