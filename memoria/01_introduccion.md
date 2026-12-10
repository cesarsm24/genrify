# 1. Introducción

## 1.1. Contexto

Genrify es el proyecto final de la segunda parte de *Aprendizaje Automático y Profundo*, del Máster Universitario en Ingeniería Informática de la Universidad de Extremadura, curso 2026/2027. Se centra en el Tema 4 de la asignatura, con redes convolucionales, arquitecturas conocidas, transfer learning y ajuste fino.

El problema elegido es la clasificación de géneros musicales. A partir de un fragmento de audio, la red decide a cuál de diez géneros pertenece. Es un problema conocido, con un conjunto de referencia público, y a la vez difícil, porque los géneros no tienen fronteras nítidas y comparten instrumentos, ritmos y producción.

## 1.2. Objetivo

Construir un clasificador de géneros musicales sobre espectrogramas y estudiar con método qué decisiones mejoran el resultado. En concreto:

1. Medir cuánto se acierta con una red convolucional entrenada desde cero.
2. Comprobar si sirve transferir lo aprendido por redes preentrenadas con fotos (ImageNet) o con sonidos (AudioSet).
3. Ajustar los hiperparámetros y la data augmentation de la mejor red.
4. Evaluarla una sola vez en un conjunto de test que no ha intervenido en ninguna decisión.
5. Explicar en qué se fija la red con Grad-CAM y SHAP.
6. Dejarla lista para usar en una demo y fácil de reproducir desde el repositorio.

## 1.3. Idea general

El sonido se convierte en una imagen, el espectrograma mel, y una red convolucional aprende a reconocer esas imágenes. Cada canción se corta en trozos de unos 3 s, la red clasifica cada trozo y la canción se queda con el género de mayor probabilidad media.

```mermaid
flowchart LR
    A["Canción"] --> B["Espectrograma<br/>mel"]
    B --> C["Trozos<br/>de 3 s"]
    C --> D["Red<br/>convolucional"]
    D --> E["Género de<br/>cada trozo"]
    E --> F["Género de<br/>la canción"]
    D --> G["Grad-CAM<br/>y SHAP"]

    classDef step fill:#f6f8fa,stroke:#16182d,color:#16182d
    classDef out fill:#16182d,stroke:#16182d,color:#ffffff
    class A,B,C,D,E step
    class F,G out
```

<p align="center"><em>Figura 1.1. De la canción al género y a la explicación.</em></p>

El conjunto de datos, GTZAN, es pequeño. Con 442 canciones de entrenamiento una red profunda sobreajusta enseguida, y por eso el transfer learning es el eje del trabajo. Lo que se estudia es desde qué tipo de datos conviene transferir y cuánto hay que reentrenar.

## 1.4. Resultado principal

La mejor red es CNN14, preentrenada con AudioSet, con sus capas congeladas y una capa nueva entrenada con data augmentation. En test acierta el género de un 80,7 ± 0,7 % de las canciones. En validación supera en diez puntos a la red entrenada desde cero. El recorrido completo se resume en el [README principal](../README.md#resultados).

## 1.5. Organización de la memoria

| Capítulo | Contenido |
|---|---|
| [2. Datos](02_datos.md) | GTZAN, sus defectos, la división filtrada y el preprocesado |
| [3. Método](03_metodo.md) | Entrenamiento, métricas, semillas y regla de decisión |
| [4. Arquitecturas](04_arquitecturas.md) | CNN propia, ResNet-18 y CNN14, congeladas o con ajuste fino |
| [5. Experimentos](05_experimentos.md) | E1 a E5 en validación |
| [6. Evaluación](06_evaluacion.md) | E6, resultado en test y análisis de errores |
| [7. Explicabilidad](07_explicabilidad.md) | E7, Grad-CAM y SHAP |
| [8. Demo y despliegue](08_demo_y_despliegue.md) | App de Gradio, pesos publicados y reproducibilidad |
| [9. Conclusiones](09_conclusiones.md) | Respuestas, límites y trabajo futuro |
| [10. Referencias](10_referencias.md) | Artículos, datos y modelos citados |

<p align="center"><em>Tabla 1.1. Capítulos de la memoria.</em></p>

Cada capítulo enlaza con el notebook que contiene el código y todas sus salidas. Las tablas se generan desde los resultados guardados en el repositorio, así que coinciden siempre con ellos.

---

<p align="center">
  <a href="../README.md#memoria">← Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="02_datos.md">2. Datos →</a>
</p>
