# 9. Conclusiones

## 9.1. Respuestas a las preguntas

| N.º | Pregunta | Respuesta |
|---|---|---|
| E1 | ¿Cuánto se acierta sin conocimiento previo? | Un 68,5 ± 2,2 % en validación, con un sobreajuste claro desde la época 13 o 14 |
| E2 | ¿Sirve lo aprendido con fotos? | Apenas. El ajuste fino de la ResNet-18 empata con E1 y solo acelera el aprendizaje |
| E3 | ¿Es mejor transferir desde sonidos? | Sí. CNN14 congelada sube a un 77,8 ± 0,8 %, nueve puntos más, y entrenando solo 20.490 parámetros |
| E4 | ¿Qué configuración funciona mejor? | La de partida. Ningún hiperparámetro mejora por encima del ruido entre semillas |
| E5 | ¿Cuánto ayuda la data augmentation? | Poco con la red congelada. Las tres técnicas juntas ganan 0,85 puntos, menos de dos canciones |
| E6 | ¿Qué géneros confunde y por qué? | Un 80,7 ± 0,7 % en test. Falla sobre todo rock, que se va a blues y metal |
| E7 | ¿En qué se fija la red? | En momentos concretos, como golpes y ataques de notas, y sobre todo en las frecuencias graves |

<p align="center"><em>Tabla 9.1. Respuesta corta de cada experimento.</em></p>

## 9.2. Lo que enseña el proyecto

El origen del conocimiento previo pesa más que el tamaño de la red. La ResNet-18 de ImageNet no mejora a una CNN de 390.890 parámetros entrenada desde cero, mientras que CNN14, entrenada con sonidos, gana nueve puntos sin tocar sus capas. Lo que aporta CNN14 es lo aprendido en AudioSet sobre instrumentos y voces, que GTZAN comparte.

Con pocos datos, reentrenar toda la red empeora el resultado. El ajuste fino de CNN14 alcanza su mejor resultado en la primera época y después sobreajusta. Ni la data augmentation lo compensa. Con 442 canciones, la mejor opción es dejar fijo el extractor de características y entrenar solo la capa nueva.

Con una validación pequeña, la mayoría de las mejoras no se distinguen del ruido. Con 197 canciones cada canción vale medio punto. La regla de la desviación combinada rechaza todos los cambios de E4 y casi todos los de E5. Sin tres semillas, varias de esas variantes se habrían adoptado por una diferencia de una o dos canciones.

Los errores se repiten entre semillas. Hay 49 canciones de test que fallan las tres, porque las tres comparten el embedding de CNN14 y solo cambia la capa nueva. El rock se confunde sobre todo con blues y metal, probablemente porque comparte con ellos guitarras y estructura de banda, y Grad-CAM muestra que la red encuentra en el mismo trozo indicios de los dos géneros.

## 9.3. Límites

- **Datos.** GTZAN tiene diez géneros, grabaciones de una época concreta y pocas canciones por género. El modelo siempre responde con uno de sus diez géneros, aunque la canción no sea de ninguno.
- **Estimación.** Con 290 canciones de test, el error típico de la accuracy ronda los 2,3 puntos. El 80,7 % es una estimación razonable, no una cifra exacta.
- **Comparación con otros trabajos.** Muchos trabajos publicados usan divisiones aleatorias o validación cruzada sobre GTZAN sin filtrar, con artistas repetidos entre particiones. Sus cifras no son comparables con las de la división filtrada.
- **Explicabilidad.** Grad-CAM y SHAP dicen dónde mira la red, no por qué decide. La resolución en frecuencia de Grad-CAM es además muy baja en CNN14.

## 9.4. Trabajo futuro

- **Combinar los cambios prometedores de E4.** El dropout de 0,2 y los trozos de 5 s mejoraron por debajo del umbral. Podrían probarse juntos y con más semillas.
- **Umbrales por género.** Las curvas ROC indican que la red ordena bien el rock aunque rara vez lo elija. Un umbral propio por género, fijado en validación, podría subir su recall.
- **Ensemble.** Promediar los modelos de varias semillas o de varias arquitecturas, como en el Tema 5 de la asignatura. Se planteó como E8 y se descartó por falta de tiempo.
- **Más datos.** Un conjunto más grande y actual, con más géneros, permitiría probar si el ajuste fino deja de sobreajustar.

---

<p align="center">
  <a href="08_demo_y_despliegue.md">← 8. Demo y despliegue</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="10_referencias.md">10. Referencias →</a>
</p>
