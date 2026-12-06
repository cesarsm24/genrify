# Glosario

| Término | Significado en este proyecto |
|---|---|
| Espectrograma mel | Imagen del sonido con el tiempo en horizontal y la frecuencia en vertical, en una escala parecida a la del oído |
| Trozo | Fragmento de pocos segundos de una canción. La red clasifica trozos y la canción se decide con la media |
| CNN | Red neuronal convolucional, que aprende filtros sobre imágenes |
| Transfer learning | Partir de una red ya entrenada en otro problema en lugar de empezar de cero |
| Congelar | Entrenar solo la última capa y dejar fijo el resto de la red |
| Ajuste fino | Reentrenar también las capas de la red preentrenada, con una tasa de aprendizaje pequeña |
| ResNet-18 | Red convolucional con conexiones residuales, preentrenada con fotos de ImageNet |
| CNN14 | Red convolucional de PANNs, preentrenada con sonidos de AudioSet |
| Data augmentation | Crear variantes de los datos de entrenamiento para que la red generalice mejor |
| SpecAugment | Aumentado que tapa franjas de tiempo y de frecuencia del espectrograma |
| Mixup | Aumentado que mezcla dos ejemplos y sus etiquetas |
| Parada temprana | Detener el entrenamiento cuando la validación deja de mejorar. Aquí se entrenan todas las épocas y se guardan los pesos de la mejor en validación |
| Semilla | Número que fija el azar del entrenamiento. Cada configuración se entrena con tres para medir cuánto varía el resultado |
| Label smoothing | Suavizar las etiquetas para que la red no se confíe en exceso |
| Accuracy | Proporción de canciones bien clasificadas, sobre el total |
| Precision | De las canciones que la red asigna a un género, proporción que es de ese género |
| Recall o sensibilidad | De las canciones de un género, proporción que la red reconoce como tal |
| Matriz de confusión | Tabla que cruza el género real con el predicho |
| F1 macro | Media del F1 de cada género, sin ponderar por su tamaño |
| Grad-CAM | Mapa de calor que señala qué zonas del espectrograma pesan en la decisión |
| SHAP | Método que reparte la decisión entre las partes de la entrada |
| Ensemble | Combinar las predicciones de varias redes |
| División filtrada | Reparto de GTZAN que evita repetir fragmentos o artistas entre particiones |
