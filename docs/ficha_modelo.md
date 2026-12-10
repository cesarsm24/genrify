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
| Arquitectura | CNN14 congelada con una capa lineal nueva sobre su embedding de 2.048 valores |
| Preentrenamiento | AudioSet (PANNs, Kong et al., 2020) |
| Entrenamiento | Recorte aleatorio, SpecAugment y mixup sobre los trozos de entrenamiento (E5) |
| Entrada | Espectrograma mel de 64 bandas a 32 kHz, en trozos de 3 s |
| Salida | Probabilidad de cada uno de los diez géneros |
| Configuración | `configs/e5_frozen_all.yaml`, semillas 42, 43 y 44 |

## Resultados

| Métrica | Validación | Test |
|---|---|---|
| Accuracy por canción | 78,7 ± 0,0 % | 80,7 ± 0,7 % |
| F1 macro | 77,9 ± 0,4 % | 80,2 ± 0,8 % |

Media ± desviación típica de las tres semillas, desde `resultados/resumen.csv`. La matriz de confusión, las curvas ROC por género y el análisis de errores están en el notebook 05 y en la memoria (E6).

## Límites conocidos

- Solo conoce diez géneros. Reggaetón, electrónica, trap o flamenco acaban asignados al género más parecido.
- Entrenado con pocos ejemplos y de una época concreta, así que generaliza peor a producciones actuales.
- Los géneros cercanos son los que más se confunden. En test, el rock acierta un 43,8 % de sus canciones y se va sobre todo a blues y metal, y el pop se va a disco en un 18,9 % de los casos.
- Grad-CAM indica dónde mira la red, no por qué decide. Es una ayuda para interpretar, no una explicación completa.

## Explicabilidad

Grad-CAM y SHAP se aplican al modelo final (E7). Las figuras de ejemplo están en la memoria y en la demo.
