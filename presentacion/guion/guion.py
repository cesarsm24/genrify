"""Guion de la presentación, en HTML listo para imprimir a PDF.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from html import escape
from pathlib import Path

HERE = Path(__file__).parent
FONT = HERE.parent.parent / "docs" / "fuente" / "inter_variable.woff2"

# Cada diapositiva con su título, los segundos que se le dedican, lo que se dice y, si hace
# falta, lo que se hace. Los separadores de sección llevan solo la frase que enlaza.
SLIDES: list[tuple[str, int, str, str]] = [
    (
        "Portada",
        15,
        "Buenas tardes. Soy César Sánchez y os presento Genrify, un clasificador de géneros "
        "musicales con redes convolucionales y transfer learning.",
        "",
    ),
    (
        "Índice",
        10,
        "Empiezo por el problema y los datos. Después la arquitectura, los siete experimentos, "
        "los resultados en test con su explicación, las conclusiones y, al final, una demo en "
        "directo.",
        "",
    ),
    ("01 Problema", 4, "Empiezo por el problema.", ""),
    (
        "¿Qué género suena?",
        22,
        "La tarea es fácil de decir. Escuchar una canción y decir a cuál de estos diez géneros "
        "pertenece, solo a partir del sonido. Lo resuelvo con redes convolucionales y transfer "
        "learning, lo del Tema 4, y además quiero saber en qué se fija la red para decidir.",
        "",
    ),
    (
        "GTZAN",
        22,
        "Uso GTZAN, el dataset de referencia en este problema. Son mil fragmentos de 30 "
        "segundos, cien por género, así que las clases están equilibradas. Lo divido en 442 "
        "canciones para entrenar, 197 para validar y 290 para test.",
        "",
    ),
    (
        "¿Por qué no un 91,5 %?",
        35,
        "Esa división no es al azar, y es importante. Sturm demostró que GTZAN tiene "
        "fragmentos repetidos y muchas canciones del mismo artista. Kong y sus coautores "
        "publicaron un 91,5 % con CNN14 y particiones al azar, donde un mismo artista puede "
        "estar en entrenamiento y en test. Yo uso la división filtrada de Kereliuk, Sturm y "
        "Larsen, sin duplicados ni artistas compartidos. Mi resultado, un 80,7 %, es más bajo, "
        "pero mide el género y no al artista.",
        "",
    ),
    (
        "Del audio a la imagen",
        30,
        "Para que una CNN pueda trabajar, convierto el audio en una imagen. La onda pasa a un "
        "espectrograma mel, con el tiempo en horizontal y la frecuencia en vertical. Cada "
        "canción se corta en 19 trozos de 3 segundos solapados. La red clasifica cada trozo y "
        "la predicción de la canción es la media. En este metal, un 96,4 %.",
        "",
    ),
    ("02 Arquitectura", 4, "Con los datos listos, paso a la arquitectura.", ""),
    (
        "Tres redes convolucionales",
        28,
        "Comparo tres redes con el mismo espectrograma y el mismo entrenamiento. Solo cambia lo "
        "que saben al empezar. Una CNN propia desde cero, una ResNet-18 preentrenada con las "
        "fotos de ImageNet y CNN14, preentrenada con el sonido de AudioSet. CNN14 gana con "
        "claridad, un 77,8 % en validación, y es la que elijo.",
        "",
    ),
    (
        "CNN14 por dentro",
        32,
        "CNN14 viene de PANNs. La entrada es un espectrograma de 64 bandas mel por 300 "
        "columnas. Pasa por seis bloques, cada uno con dos convoluciones 3 por 3, BatchNorm y "
        "ReLU, y un pooling medio que reduce la imagen. Los canales suben de 64 a 2.048. "
        "Después hay un pooling global y un embedding de 2.048. Congelo los 79,7 millones de "
        "parámetros y solo entreno la capa nueva, con 20.490 parámetros, que da los diez "
        "géneros.",
        "",
    ),
    (
        "Cómo se entrena",
        25,
        "Entreno con AdamW, tasa 0,001 y decaimiento coseno durante 30 épocas. La pérdida es "
        "la entropía cruzada con label smoothing de 0,1, los lotes son de 32 trozos y hay un "
        "dropout de 0,5 antes de la capa nueva. Guardo la época con mejor validación y repito "
        "todo con tres semillas, para dar siempre media y desviación.",
        "",
    ),
    ("03 Experimentos", 4, "Paso a los experimentos.", ""),
    (
        "Siete experimentos",
        28,
        "Son siete y cada uno cambia un solo factor. De E1 a E3 comparo las redes, E4 ajusta "
        "hiperparámetros, E5 prueba data augmentation, E6 es el test y E7 la explicabilidad. "
        "Todas las decisiones se toman en validación, y un cambio solo se acepta si mejora más "
        "que la variación entre semillas. El test se usa una sola vez, al final. CNN14 la "
        "entrené en Google Colab con una T4.",
        "",
    ),
    (
        "Código reproducible",
        18,
        "Todo se puede repetir. El código está en PyTorch, cada experimento es un YAML, el "
        "entorno está fijado con uv, los tests pasan en los tres sistemas operativos y los "
        "pesos están publicados en el repositorio.",
        "",
    ),
    (
        "Preentrenar con audio gana",
        22,
        "Primer resultado. CNN14 congelada gana 9,3 puntos a la CNN propia. ResNet-18 apenas "
        "mejora, así que lo que ayuda es haber aprendido con sonido y no con fotos. Y ajustar "
        "toda CNN14 sale peor que congelarla.",
        "",
    ),
    (
        "El ajuste fino sobreajusta",
        22,
        "Las curvas explican por qué. Con ajuste fino la red llega al 100 % en entrenamiento "
        "en pocas épocas, pero en validación se queda por debajo de la congelada. Con 442 "
        "canciones, ajustar 80 millones de parámetros sobreajusta.",
        "",
    ),
    (
        "Ningún ajuste gana con claridad",
        20,
        "En E4 pruebo la tasa de aprendizaje, la duración del trozo y el dropout. Ninguna "
        "variante pasa la regla de decisión, todas quedan cerca de la banda gris. Me quedo con "
        "los valores de partida.",
        "",
    ),
    (
        "Data augmentation",
        18,
        "E5 añade data augmentation, solo en entrenamiento. Recorte aleatorio, SpecAugment, "
        "que tapa franjas de tiempo y de frecuencia, y mixup, que mezcla dos trozos y sus "
        "etiquetas.",
        "",
    ),
    (
        "Juntas ganan por poco",
        18,
        "Por separado ninguna pasa la regla. Las tres juntas sí, por poco, con un 78,7 %. Esa "
        "es la configuración que llevo a test.",
        "",
    ),
    ("04 Resultados", 4, "Y ahora, el test.", ""),
    (
        "290 canciones nunca vistas",
        28,
        "Sobre 290 canciones que la red no ha visto nunca, un 80,7 % de accuracy y un 80,2 % "
        "de F1 macro. Son dos puntos más que en validación, algo que cabe en el error de "
        "muestreo, de unos 2,3 puntos con tan pocas canciones.",
        "",
    ),
    (
        "Rock, el género que más falla",
        15,
        "Por géneros, clásica y jazz casi no fallan. Rock es el peor, con un 43,8 % de recall.",
        "",
    ),
    (
        "Dónde se confunde",
        22,
        "La matriz de confusión dice a dónde van los errores. Casi un 23 % del rock acaba en "
        "blues, casi un 19 % del pop en disco y un 11,5 % del reggae en hip-hop. Son géneros "
        "vecinos, con instrumentos y ritmos parecidos.",
        "",
    ),
    (
        "¿En qué se fija la red?",
        22,
        "Para explicar las decisiones uso Grad-CAM, que marca las zonas del espectrograma que "
        "más pesan. En los diez géneros la red se fija en franjas verticales estrechas, que "
        "coinciden con golpes y ataques de notas.",
        "",
    ),
    (
        "Los graves pesan más",
        18,
        "SHAP lo completa por frecuencias. El rango de 50 a 250 hercios, el de bombos y bajos, "
        "es el que más pesa en todos los géneros.",
        "",
    ),
    ("05 Conclusiones", 4, "Cierro con las conclusiones.", ""),
    (
        "Qué se ha aprendido",
        25,
        "Me quedo con cuatro ideas. Preentrenar con audio es lo que más ayuda. Con pocos datos, "
        "congelar es mejor que ajustar. El 80,7 % es una cifra honesta, con una división sin "
        "artistas repetidos. Y la red decide sobre todo por los golpes y los graves.",
        "",
    ),
    (
        "Límites y líneas futuras",
        25,
        "Hay límites. GTZAN es pequeño y antiguo, con 290 canciones el margen es de unos dos "
        "puntos y la explicabilidad dice dónde mira la red, pero no por qué decide. Como líneas "
        "futuras, combinar los ajustes prometedores de E4, umbrales por género para el rock y "
        "más datos.",
        "",
    ),
    (
        "06 Demo",
        50,
        "Para terminar, la demo. En la primera pestaña elijo un ejemplo que el modelo no vio al "
        "entrenar y lo analizo. Sale el género, la probabilidad media de los trozos y el reparto "
        "entre los diez géneros. En la segunda pestaña, Adivinar el género, el público vota "
        "antes de ver qué responde la red.",
        "Pulsar Empezar la demo. Tener la demo arrancada antes con uv run poe demo y los "
        "ejemplos ensayados. Volver a la presentación al acabar.",
    ),
    ("Referencias", 3, "", "Pasar sin detenerse. Está para consultarla después."),
    (
        "Gracias",
        10,
        "El código, la memoria y los pesos están en el repositorio, en este QR. Muchas gracias.",
        "",
    ),
    ("¿Preguntas?", 0, "", "Turno de preguntas, unos cinco minutos."),
]

# Cifras que conviene tener a mano en las preguntas, todas de las diapositivas y la memoria.
CHEAT_SHEET: list[tuple[str, str]] = [
    ("Test, configuración elegida", "80,7 ± 0,7 % de accuracy y 80,2 ± 0,8 % de F1 macro"),
    ("Validación de la misma", "78,7 %. En test, 2,0 puntos más"),
    ("Error de muestreo del test", "Unos 2,3 puntos con 290 canciones"),
    ("E1 a E3 en validación", "CNN propia 68,5 %, ResNet-18 68,9 %, CNN14 congelada 77,8 %"),
    ("CNN14 con ajuste fino", "76,1 %, 1,7 puntos menos que congelada"),
    ("Regla de decisión", "La mejora supera la desviación típica combinada de las dos"),
    ("Parámetros", "CNN14 79,7 M congelados, capa nueva 20.490 entrenables"),
    ("Entrada de CNN14", "Audio a 32 kHz, 64 bandas mel, trozos de 3 s con 300 columnas"),
    ("Peor género", "Rock, 43,8 % de recall. Un 22,9 % acaba en blues"),
    ("Literatura", "91,5 % de Kong et al. (2020) con particiones al azar"),
]


def minutes(seconds: int) -> str:
    """Segundos como minutos y segundos, con el formato 1:05."""
    return f"{seconds // 60}:{seconds % 60:02d}"


def slide_block(number: int, start: int, slide: tuple[str, int, str, str]) -> str:
    """Bloque HTML de una diapositiva, con su minuto de inicio y su duración."""
    title, seconds, speech, action = slide
    divider = title[:2].isdigit()
    speech_html = f'<p class="speech">{escape(speech)}</p>' if speech else ""
    action_html = f'<p class="action">{escape(action)}</p>' if action else ""
    return (
        f'<section class="slide{" divider" if divider else ""}">'
        f'<div class="head"><span class="number">{number}</span><h2>{escape(title)}</h2>'
        f'<span class="time">{minutes(start)}, {seconds} s</span></div>'
        f"{speech_html}{action_html}</section>"
    )


def build() -> str:
    """Documento HTML completo del guion."""
    blocks, start = [], 0
    for number, slide in enumerate(SLIDES, start=1):
        blocks.append(slide_block(number, start, slide))
        start += slide[1]
    sheet = "".join(f"<tr><th>{escape(a)}</th><td>{escape(b)}</td></tr>" for a, b in CHEAT_SHEET)
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Guion de la presentación de Genrify</title>
<style>
@font-face {{ font-family: Inter; src: url("{FONT.as_uri()}") format("woff2");
  font-weight: 100 900; }}
@page {{ size: A4; margin: 16mm 16mm 18mm; }}
body {{ font-family: Inter, sans-serif; color: #16182d; font-size: 10.5pt; line-height: 1.5;
  margin: 0; }}
h1 {{ font-size: 24pt; font-weight: 800; letter-spacing: -0.02em; margin: 0; }}
.sub {{ color: #5b6070; margin: 4px 0 14px; }}
.tips {{ background: #f6f8fa; border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; }}
.tips p {{ margin: 3px 0; }}
.slide {{ break-inside: avoid; padding: 9px 0 10px; border-top: 1px solid #d9dce3; }}
.head {{ display: flex; align-items: baseline; gap: 10px; }}
.number {{ display: inline-grid; place-items: center; min-width: 22px; height: 22px;
  border-radius: 11px;
  background: #16182d; color: white; font-size: 9pt; font-weight: 700; }}
h2 {{ font-size: 12pt; font-weight: 800; margin: 0; flex: 1; }}
.time {{ font-size: 9pt; color: #5b6070; font-variant-numeric: tabular-nums; }}
.speech {{ margin: 5px 0 0 32px; }}
.action {{ margin: 4px 0 0 32px; color: #5b6070; font-style: italic; }}
.divider h2 {{ color: #5b6070; }}
.divider .number {{ background: #8a8fa0; }}
h3 {{ font-size: 13pt; font-weight: 800; margin: 18px 0 6px; break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; break-inside: avoid; }}
th, td {{ text-align: left; vertical-align: top; padding: 5px 8px; border-top: 1px solid #d9dce3; }}
th {{ width: 34%; font-weight: 700; }}
</style></head><body>
<h1>Guion de la presentación</h1>
<p class="sub">Genrify. Clasificación de géneros musicales con CNN y transfer learning.
César Sánchez Montes. Diez minutos y cinco de preguntas.</p>
<div class="tips">
<p><b>Ritmo.</b> Unos {minutes(start)} en total, con la demo incluida. Hacia el minuto 2:20
se llega a la arquitectura, hacia el 6:20 a los resultados y hacia el 9:00 a la demo.</p>
<p><b>Pasos.</b> En las diapositivas con frase final o con gráfica, la frase aparece en un
segundo paso. Se avanza con la flecha cuando se llega a ella al hablar.</p>
<p><b>Si se va justo de tiempo.</b> Abreviar E4 y el código reproducible, que se entienden
con la diapositiva a la vista.</p>
<p><b>Antes de empezar.</b> Arrancar la demo con uv run poe demo, abrir la presentación a
pantalla completa con la tecla f y comprobar que el botón de la demo la encuentra.</p>
</div>
{"".join(blocks)}
<h3>Cifras a mano para las preguntas</h3>
<table>{sheet}</table>
</body></html>
"""


if __name__ == "__main__":
    # Espacio que no se parte delante de los símbolos, para que «%» no quede solo en una línea.
    (HERE / "guion.html").write_text(build().replace(" %", "\u00a0%"), encoding="utf-8")
