# Ficha del modelo

Descripción del modelo final de Genrify. Sirve de base para la discusión y las conclusiones de la memoria. Las cifras se rellenan desde `resultados/resumen.csv` cuando termina E6, nunca a mano.

## Qué hace

Recibe un archivo de audio y devuelve la probabilidad de cada uno de los diez géneros de GTZAN, para cada trozo y para la canción entera. Para cualquier trozo puede mostrar un mapa Grad-CAM con las zonas del espectrograma que más han pesado en la decisión.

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
| Pesos | Release `modelos-v1` de GitHub, con `uv run poe download-models`. Cada archivo guarda solo la capa lineal entrenada (unos 80 KB) y su SHA-256 está en `configs/models.yaml`. El resto de CNN14 se completa con los pesos de AudioSet de Zenodo |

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

Grad-CAM y SHAP se aplican al modelo de la primera semilla de la configuración elegida (E7, notebook 06). Las canciones que se explican son de test y se eligen con las predicciones que guardó E6.

- Grad-CAM, sobre la salida del cuarto bloque de CNN14, marca momentos concretos de cada trozo, franjas estrechas que coinciden con golpes y ataques de notas. Esa capa solo conserva cuatro bandas de frecuencia, así que el mapa localiza bien el momento y poco la frecuencia.
- SHAP da la importancia de cada píxel. El rango de 50 a 250 Hz es el de más importancia en los diez géneros, con entre el 28 y el 45 % del total, sobre todo en hip-hop, disco, clásica y reggae.
- La demo muestra el mapa Grad-CAM de cualquier trozo, con la misma capa que E7.
