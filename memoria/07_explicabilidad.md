# 7. Explicabilidad

E7 aplica dos métodos de explicabilidad a la red elegida, para ver en qué partes del espectrograma se apoya al decidir. Se explica el modelo de la primera semilla, el mismo que usa la demo. Las canciones son de test y se eligen con las predicciones que guardó E6, así que la explicación no toma ninguna decisión nueva con el test. El código está en [`notebooks/06_e7_explicabilidad.ipynb`](../notebooks/06_e7_explicabilidad.ipynb) y los parámetros en `configs/e7_explainability.yaml`.

## 7.1. Métodos

| Método | Idea | Qué da |
|---|---|---|
| Grad-CAM (Selvaraju et al., 2017) | Pondera los mapas de activación de una capa convolucional con la media del gradiente del género sobre cada mapa | Un mapa de calor con la resolución de esa capa, estirado al tamaño del espectrograma |
| SHAP (Lundberg y Lee, 2017) | Reparte la puntuación del género entre los píxeles con valores de Shapley, frente a un conjunto de referencia | Un valor por píxel, positivo si empuja hacia el género y negativo si lo aleja |

<p align="center"><em>Tabla 7.1. Los dos métodos de E7.</em></p>

El Grad-CAM se calcula sobre la salida del cuarto bloque de CNN14. El último bloque reduce la frecuencia a dos bandas, demasiado poco para ver qué zona pesa. SHAP se calcula con `GradientExplainer` de la librería shap, con una referencia de 20 trozos de entrenamiento.

Cada canción se representa con su trozo de 3 s más seguro para el género que se explica.

## 7.2. Grad-CAM por género

<p align="center">
  <img src="../figuras/e7_gradcam.png" alt="Grad-CAM de un trozo de cada género en test" width="900">
</p>
<p align="center"><em>Figura 7.1. Grad-CAM del trozo más seguro de la canción de test mejor clasificada de cada género. Los tonos claros marcan lo que más empuja la puntuación del género.</em></p>

CNN14 se fija en momentos concretos de cada trozo. En los diez géneros el mapa se concentra en franjas verticales estrechas que coinciden con golpes y ataques de notas, y el resto del trozo apenas cuenta.

Lo que dice de la frecuencia es poco fiable. La salida del cuarto bloque solo conserva cuatro bandas de frecuencia, y el mapa se estira hasta las del espectrograma. Grad-CAM localiza bien el momento y mal la altura.

## 7.3. Errores de rock que van a blues

La confusión más frecuente de E6 es rock con blues. Para las tres canciones de rock con más probabilidad de blues se dibuja el mismo trozo dos veces, con el Grad-CAM del género que elige la red y con el del género real.

<p align="center">
  <img src="../figuras/e7_gradcam_errores.png" alt="Grad-CAM hacia blues y hacia rock en canciones de rock mal clasificadas" width="900">
</p>
<p align="center"><em>Figura 7.2. Tres canciones de rock que la red clasifica como blues. Arriba, el mapa hacia blues. Abajo, el mapa hacia rock sobre el mismo trozo.</em></p>

Los dos mapas marcan momentos distintos del mismo trozo. El de blues cae sobre todo por debajo de 1.000 Hz y el de rock entre 2.000 y 8.000 Hz, aunque con cuatro bandas es solo una indicación gruesa. La red encuentra indicios de los dos géneros y pesan más los de blues, con una probabilidad de blues de 0,29 a 0,43 frente a 0,10 a 0,18 de rock.

## 7.4. SHAP por rangos de frecuencia

SHAP trabaja píxel a píxel y sí permite comparar frecuencias. Como en el ejemplo de SHAP de las diapositivas de la asignatura, la importancia se resume con la media del valor absoluto. Aquí se agrupa en cuatro rangos de frecuencia y se da qué parte de la importancia total de cada género cae en cada uno, con cinco canciones bien clasificadas por género.

<p align="center">
  <img src="../figuras/e7_shap.png" alt="Reparto de la importancia SHAP por rango de frecuencia" width="620">
</p>
<p align="center"><em>Figura 7.3. Porcentaje de la importancia SHAP de cada género que cae en cada rango de frecuencia.</em></p>

<details>
<summary>Tabla con un decimal</summary>

<!-- tabla:e7_shap -->

| Género | 50 a 250 Hz | 250 a 1.000 Hz | 1.000 a 4.000 Hz | 4.000 a 14.000 Hz |
|---|---:|---:|---:|---:|
| Blues | **27,9 %** | 21,0 % | 26,6 % | 24,6 % |
| Clásica | **41,0 %** | 16,8 % | 18,9 % | 23,3 % |
| Country | **28,7 %** | 23,2 % | 24,0 % | 24,1 % |
| Disco | **42,0 %** | 18,7 % | 19,5 % | 19,9 % |
| Hip-hop | **45,1 %** | 21,3 % | 16,5 % | 17,1 % |
| Jazz | **28,4 %** | 23,1 % | 26,9 % | 21,5 % |
| Metal | **33,9 %** | 19,4 % | 22,3 % | 24,4 % |
| Pop | **33,3 %** | 20,4 % | 20,7 % | 25,7 % |
| Reggae | **38,6 %** | 22,6 % | 20,5 % | 18,3 % |
| Rock | **33,2 %** | 22,7 % | 23,3 % | 20,9 % |

<!-- /tabla:e7_shap -->

<p align="center"><em>Tabla 7.2. Reparto de la importancia SHAP, con el rango de más peso de cada género en negrita.</em></p>

</details>

El rango de 50 a 250 Hz, el de bombos, bajos y graves, es el de más importancia en los diez géneros, con entre el 28 y el 45 % del total. Hip-hop, disco, clásica y reggae son los que más dependen de él. Blues, country y jazz reparten la importancia de forma casi uniforme, entre el 21 y el 29 % por rango.

## 7.5. Grad-CAM y SHAP sobre el mismo trozo

<p align="center">
  <img src="../figuras/e7_comparacion.png" alt="Espectrograma, Grad-CAM y SHAP de clásica, metal y hip-hop" width="820">
</p>
<p align="center"><em>Figura 7.4. Espectrograma, Grad-CAM y parte positiva de SHAP sobre el mismo trozo de clásica, metal y hip-hop. SHAP se promedia en bloques pequeños y los dos mapas se escalan de 0 a 1.</em></p>

Los dos métodos señalan los mismos momentos en los tres géneros, hacia los 10,4 s en clásica, los 27,8 s en metal y los 16,5 s en hip-hop. Se calculan de forma muy distinta, así que esa coincidencia da algo más de confianza en que esos momentos pesan de verdad en la decisión.

Aun así, los dos indican dónde mira la red y no por qué decide un género. Sirven para interpretar el modelo, pero no bastan para explicar todo su comportamiento.

---

<p align="center">
  <a href="06_evaluacion.md">← 6. Evaluación</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="08_demo_y_despliegue.md">8. Demo y despliegue →</a>
</p>
