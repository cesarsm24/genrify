# 3. Método

Con 197 canciones en validación, una sola ejecución no distingue una mejora real del ruido. El método se diseña para que cada decisión se apoye en algo más que una cifra suelta. Se fijan el entrenamiento, las métricas, las semillas y una regla explícita para aceptar un cambio.

## 3.1. Recorrido experimental

Los experimentos se encadenan. Cada uno parte de la mejor configuración del anterior y cambia un solo factor, de modo que cualquier diferencia solo puede venir de ese factor o de la variación entre semillas.

```mermaid
flowchart LR
    E1["E1<br/>CNN propia<br/>desde cero"] --> E2["E2<br/>ResNet-18<br/>de ImageNet"]
    E2 --> E3["E3<br/>CNN14<br/>de AudioSet"]
    E3 --> E4["E4<br/>Hiperparámetros"]
    E4 --> E5["E5<br/>Data<br/>augmentation"]
    E5 --> E6["E6<br/>Test,<br/>una sola vez"]
    E6 --> E7["E7<br/>Grad-CAM<br/>y SHAP"]

    classDef valid fill:#f6f8fa,stroke:#16182d,color:#16182d
    classDef test fill:#16182d,stroke:#16182d,color:#ffffff
    class E1,E2,E3,E4,E5 valid
    class E6,E7 test
```

<p align="center"><em>Figura 3.1. De E1 a E5 se elige con la partición de validación. E6 y E7 trabajan con la partición de test y no deciden nada.</em></p>

| N.º | Experimento | Pregunta |
|---|---|---|
| E1 | CNN propia desde cero | ¿Cuánto se acierta sin conocimiento previo? |
| E2 | ResNet-18 de ImageNet, congelada y con ajuste fino | ¿Sirve lo aprendido con fotos? |
| E3 | CNN14 de AudioSet, congelada y con ajuste fino | ¿Es mejor transferir desde sonidos? |
| E4 | Tasa de aprendizaje, duración del trozo y dropout | ¿Qué configuración funciona mejor? |
| E5 | Recorte aleatorio, SpecAugment y mixup | ¿Cuánto ayuda la data augmentation? |
| E6 | Evaluación en test y análisis de errores | ¿Qué géneros confunde y por qué? |
| E7 | Grad-CAM y SHAP | ¿En qué se fija la red? |

<p align="center"><em>Tabla 3.1. Experimentos y la pregunta que responde cada uno.</em></p>

## 3.2. Entrenamiento

Todas las redes se entrenan igual, con los valores de `configs/base.yaml`. Solo cambia lo que estudia cada experimento.

| Elemento | Valor |
|---|---|
| Optimizador | AdamW, con una penalización de los pesos de 0,0001 |
| Tasa de aprendizaje | 0,001 con decaimiento coseno hasta casi cero. Con ajuste fino, 0,0001 |
| Épocas | 30, sin parada temprana |
| Lote | 32 trozos |
| Pérdida | Entropía cruzada con label smoothing de 0,1 |
| Modelo que se guarda | El de la época con mejor accuracy por canción en validación |

<p align="center"><em>Tabla 3.2. Parámetros comunes de entrenamiento.</em></p>

No se usa parada temprana. Con una validación tan ruidosa, un pico casual en las primeras épocas cortaría el entrenamiento antes de que el decaimiento coseno baje la tasa, y las semillas dejarían de ser comparables. Se entrenan siempre las 30 épocas y se guardan los pesos de la mejor.

Elegir la mejor época con la validación favorece un poco a la cifra de validación. Para medir ese sesgo, cada notebook da también la media de las cinco últimas épocas, cuando la tasa ya es casi cero y la red apenas cambia.

## 3.3. Métricas

La red clasifica trozos de 3 s, pero la pregunta es el género de una canción. Cada canción se decide con la media de las probabilidades de sus 19 trozos, y su género es el de mayor probabilidad media.

```mermaid
flowchart LR
    A["Canción<br/>de 30 s"] --> B["Espectrograma<br/>mel"]
    B --> C["19 trozos<br/>de 3 s"]
    C --> D["Red<br/>convolucional"]
    D --> E["Probabilidades<br/>de cada trozo"]
    E --> F["Media de<br/>los trozos"]
    F --> G["Género de<br/>la canción"]

    classDef step fill:#f6f8fa,stroke:#16182d,color:#16182d
    classDef out fill:#16182d,stroke:#16182d,color:#ffffff
    class A,B,C,D,E,F step
    class G out
```

<p align="center"><em>Figura 3.2. Voto por canción a partir de las probabilidades de sus trozos.</em></p>

Las métricas se nombran como en las diapositivas de la asignatura.

- **Accuracy por canción.** Proporción de canciones bien clasificadas. Es la cifra principal.
- **F1 macro.** Media del F1 de los diez géneros. Pesa igual cada género, algo necesario con particiones desequilibradas.
- **Precision, recall y F1 por género.** Se usan en E6 para ver qué géneros fallan.
- **Matriz de confusión y curvas ROC.** Muestran con qué se confunde cada género y lo bien que la red ordena las canciones.

Las cifras se dan en porcentaje con un decimal y coma decimal, como media ± desviación típica de las tres semillas. Las tablas de esta memoria se generan desde los CSV de [`resultados/`](../resultados/) con `uv run poe docs`, y ninguna cifra de una tabla se copia a mano.

## 3.4. Semillas y regla de decisión

Cada configuración se entrena con las semillas 42, 43 y 44. Nunca se elige ni se presenta la mejor semilla por separado.

Una variante sustituye a la configuración de partida solo si su media la supera por más de la desviación típica combinada de las dos:

```
media(variante) − media(partida) > √(σ²(variante) + σ²(partida))
```

Si ninguna variante pasa la regla, se mantiene la de partida y el factor se anota como poco influyente. La regla es deliberadamente exigente. Con tres semillas y 197 canciones, una ganancia de medio punto equivale a una canción y no basta para cambiar de modelo.

## 3.5. Validación y test

- **Validación** (197 canciones). Elige la arquitectura, los hiperparámetros, la data augmentation y la época de cada entrenamiento.
- **Test** (290 canciones). Se usa una sola vez, en E6, con los modelos de las tres semillas de la configuración elegida. E7 explica canciones de test elegidas con las predicciones que guardó E6, sin tomar ninguna decisión nueva.

Ningún artista aparece en dos particiones, así que la cifra de test estima el rendimiento con canciones y artistas que la red no ha visto.

## 3.6. Entorno y reproducibilidad

| Pieza | Cómo se resuelve |
|---|---|
| Entorno | Python 3.12 y 3.13 con uv, con todas las versiones fijadas en `uv.lock` |
| Tareas | poethepoet (`uv run poe ...`), iguales en todos los sistemas |
| Hardware | Mac con GPU MPS y 8 GB de RAM para E1 y E2. Google Colab con una Tesla T4 para CNN14 |
| Sistemas | macOS, Linux, Windows y Colab, con el dispositivo elegido en este orden: CUDA, MPS y CPU |
| Configuración | Un YAML por experimento en [`configs/`](../configs/), que hereda de `base.yaml` |
| Trazabilidad | Cada fila de `resultados/resumen.csv` guarda la semilla, las épocas, la configuración y el commit |
| Pruebas | Tests con pytest y GitHub Actions en los tres sistemas y las dos versiones de Python en cada push |

<p align="center"><em>Tabla 3.3. Herramientas que permiten repetir los resultados.</em></p>

Los notebooks de [`notebooks/`](../notebooks/) se ejecutan de principio a fin con las salidas guardadas. En Colab su primera celda clona el repositorio, instala el paquete, monta Drive y prepara los datos. En local esa celda no hace nada.

---

<p align="center">
  <a href="02_datos.md">← 2. Datos</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="04_arquitecturas.md">4. Arquitecturas →</a>
</p>
