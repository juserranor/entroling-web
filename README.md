# EntroLing

<p align="center"><img src="web/img/logo-completo.png" alt="EntroLing" width="480"></p>

**Identificación de idioma y atribución de autoría mediante entropía y divergencia de Kullback-Leibler**

Proyecto de *Teoría de la Información y Sistemas de Comunicación*, Universidad Nacional de Colombia, sede Bogotá.
Miguel Ángel Citarella Camargo y Juan David Serrano Ruiz.

EntroLing recibe un texto y responde dos preguntas: **¿en qué idioma está?** (español, inglés, portugués, francés o alemán) y **¿cuál de los autores conocidos lo escribió?** (Cervantes, Galdós, Blasco Ibáñez o Pardo Bazán). Para eso mide cuántos bits por símbolo necesita el modelo de n-gramas de cada fuente para describir el texto y elige el que lo hace con menos:

```
L̂ = arg min_k  Ĥ(x; M_k),     Ĥ(x; M) = −(1/n) Σ log₂ p̂_M(x_i | x_{i−k} … x_{i−1})
```

No usa redes neuronales: solo entropía, entropía cruzada, divergencia KL y codificación de Huffman.

## Resultados principales

| Orden | n = 10 | n = 20 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|---|
| k = 0 (unigramas) | 50,9 | 63,3 | 81,7 | 92,5 | 98,5 | 99,8 |
| k = 1 (bigramas) | 77,1 | 92,0 | 98,9 | 99,7 | 100 | 100 |
| k = 2 (trigramas) | 85,8 | 95,6 | 99,5 | 99,9 | 100 | 100 |
| k = 3 (tetragramas) | 89,3 | 96,9 | 99,9 | 100 | 100 | 100 |

*Exactitud [%] de identificación de idioma con 300 fragmentos por idioma, tomados de obras de prueba que el modelo no vio al entrenar.*

En autoría, con tetragramas se llega al 91,9 % con 1 000 caracteres y al 99,0 % con 5 000. La mayor confusión entre idiomas aparece entre español y portugués, como se esperaba. Las tablas completas están en `resultados/`.

## Estructura

```
entroling/
├── entroling/            # paquete Python (arquitectura del preinforme, sección 4.2)
│   ├── corpus.py         # catálogo, descarga y partición entrenamiento/prueba
│   ├── preproceso.py     # normalización al alfabeto de 27 símbolos
│   ├── modelo.py         # ModeloNGramas: conteo, suavizado y p(x | s)
│   ├── medidas.py        # entropía, F_k, redundancia, KL, información mutua
│   ├── huffman.py        # código de Huffman, longitud media y eficiencia
│   ├── clasificador.py   # regla de mínima entropía cruzada y margen
│   ├── experimentos.py   # barrido de longitudes y órdenes, matrices de confusión
│   └── exportar_web.py   # exporta modelos y resultados a JSON
├── entrenar.py           # pipeline completo
├── tests/                # pruebas unitarias
├── resultados/           # CSV y figuras PNG para el informe
├── web/                  # página estática que se publica en Vercel
│   ├── index.html
│   ├── css/styles.css
│   ├── js/app.js         # el mismo clasificador, reimplementado en JavaScript
│   └── data/*.json       # modelos entrenados y resultados
└── vercel.json
```