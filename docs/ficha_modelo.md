# Ficha del modelo

Descripción del modelo final de Genrify. Sirve de base para la discusión y las conclusiones de la memoria. Las cifras se rellenan desde `resultados/resumen.csv` cuando termina E6, nunca a mano.

## Qué hace

Recibe un archivo de audio y devuelve la probabilidad de cada uno de los diez géneros de GTZAN, para cada tramo y para la canción entera. Para cualquier tramo puede mostrar un mapa Grad-CAM con las zonas del espectrograma que más han pesado en la decisión.

## Uso previsto

- Demostración en clase y en la presentación del proyecto.
- Ejemplo didáctico de redes convolucionales, transfer learning y explicabilidad.

## Usos no previstos

- Etiquetar catálogos de música reales o tomar decisiones sobre artistas.
- Clasificar géneros que no están en GTZAN. El modelo siempre responde con uno de sus diez géneros, aunque la canción no sea de ninguno.

## Modelo elegido

| Dato | Valor |
|---|---|
| Arquitectura | Se elige en validación entre la CNN propia, ResNet-18 y CNN14 |
| Preentrenamiento | ImageNet (ResNet-18) o AudioSet (CNN14) |
| Entrada | Espectrograma mel de un trozo de pocos segundos |
| Salida | Probabilidad de cada uno de los diez géneros |
| Configuración | Archivo de `configs/` y commit, tal como figuran en `resultados/resumen.csv` |

## Resultados

| Métrica | Validación | Test |
|---|---|---|
| Accuracy | Media ± desviación de las tres semillas, desde `resumen.csv` | Media ± desviación de las tres semillas, desde `resumen.csv` |
| F1 macro | Media ± desviación de las tres semillas, desde `resumen.csv` | Media ± desviación de las tres semillas, desde `resumen.csv` |

La matriz de confusión, las curvas ROC por género y el análisis de errores están en la memoria (E6).

## Límites conocidos

- Solo conoce diez géneros. Reggaetón, electrónica, trap o flamenco acaban asignados al género más parecido.
- Entrenado con pocos ejemplos y de una época concreta, así que generaliza peor a producciones actuales.
- Los géneros cercanos, como rock, blues y metal o disco y pop, son los que más se confunden.
- Grad-CAM indica dónde mira la red, no por qué decide. Es una ayuda para interpretar, no una explicación completa.

## Explicabilidad

Grad-CAM y SHAP se aplican al modelo final (E7). Las figuras de ejemplo están en la memoria y en la demo.
