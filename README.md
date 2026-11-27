# Coste de entrenamiento: full FT vs LoRA vs QLoRA

Medición del coste de entrenar **Qwen3-0.6B** en una sola GPU bajo tres configuraciones,
barriendo la longitud de secuencia. Mide **tokens por segundo** y **pico de VRAM**, no
calidad: la pregunta es qué cabe y qué tarda, no qué aprende.

## Entorno

```
[PEGA AQUÍ EL CONTENIDO DE entorno.txt]
```

Un benchmark sin entorno declarado no es reproducible. `benchmark.py` escribe ese fichero
solo, con las versiones de todo y el modelo de GPU, para que no haya que fiarse de la memoria.

## Resultados

![tokens por segundo](tokens_por_s.png)
![pico de VRAM](vram_pico.png)

Datos completos en `results.csv`.

## Metodología

- 3 pasos de calentamiento descartados, 20 pasos medidos por punto.
- `torch.cuda.synchronize()` a ambos lados del cronómetro: sin esto se mide el encolado
  de kernels, no la ejecución.
- `torch.cuda.reset_peak_memory_stats()` antes de **cada** punto, no una vez al principio.
- Datos sintéticos con semilla fija, idénticos para las tres configuraciones.
- `use_cache=False` durante el entrenamiento.
- Los OOM se registran como resultado y la ejecución continúa.

### Decisiones de diseño

**`batch_size=1` por defecto.** Con batch 1 los tokens por paso son exactamente `seq_len`,
así que `tokens/s` compara limpio entre longitudes. Y deja margen de memoria para llegar a
2048 en una T4. Se puede subir con `--batch_size 4`, pero hay que subirlo **en todas las
configuraciones** o la comparación se rompe.

**Datos sintéticos (`torch.randint`).** El benchmark mide coste computacional, no calidad.
Tokens aleatorios dan exactamente la misma carga de trabajo que texto real y eliminan la
variable del dataset. Con semilla fija, las tres configuraciones ven los mismos datos.

**`model.config.use_cache = False`.** El KV cache es para inferencia. Dejarlo activo durante
el entrenamiento consume memoria que no deberías estar contando.

**Los dos `torch.cuda.synchronize()` alrededor del cronómetro.** CUDA es asíncrono: sin
sincronizar, `time.perf_counter()` mide lo que tarda Python en encolar trabajo, no lo que
tarda la GPU en hacerlo. Saldrían números absurdamente buenos y constantes. Este es el error
que invalida la mayoría de benchmarks caseros.

**`reset_peak_memory_stats()` antes de cada punto.** Si no, se arrastra el pico de la
configuración anterior y todas las medidas posteriores quedan igualadas al máximo de la
primera.

### Qué NO dicen estos números

Tres salvedades que cambian cómo hay que leer la tabla:

- **La memoria de `full` es una cota inferior, no el coste real de un full fine-tuning
  serio.** Aquí los pesos se cargan en bf16/fp16 y AdamW guarda sus estados en ese mismo
  dtype. Un entrenamiento en precisión mixta de verdad mantiene copia maestra en fp32 y
  estados de optimizador en fp32: eso es aproximadamente el **doble** de memoria de
  optimizador que la que aparece aquí. La comparación entre configuraciones sigue siendo
  justa (las tres se miden igual), pero no extrapoles el número de `full` a tu receta.
- **`pct_entrenable` no es comparable entre `qlora` y el resto.** bitsandbytes guarda los
  pesos de 4 bits empaquetados en `uint8`, así que `p.numel()` devuelve la mitad de los
  elementos lógicos y `params_total` sale deflactado. El porcentaje de `lora` sí es el real.
- **Compara `vram_reservada_gib` con los 16 GiB de la T4, no `vram_pico_gib`.** El primero
  es lo que el asignador le pidió al driver; el segundo solo cuenta tensores vivos y deja
  fuera los bloques cacheados y el contexto CUDA. Para "¿cabe esto?", el bueno es el reservado.
- **Sin gradient checkpointing en ninguna configuración.** Activarlo cambiaría el equilibrio
  entre memoria y velocidad, y lo cambiaría de forma distinta en cada una.

## Qué significan estos números

[ESCRIBE AQUÍ, EN TUS PALABRAS, LO QUE VES EN TUS GRÁFICAS.
Esta sección es la que distingue el repo. Preguntas a responder:
¿dónde se cruzan las curvas y por qué? ¿cuánto ahorra LoRA en memoria
y cuánto cuesta QLoRA en velocidad? ¿por qué entrenar <1% de los
parámetros no da una mejora del 99% en velocidad?]

### Comprobaciones de sanidad

Si la medición está sana, deberían cumplirse estas tres. Si alguna falla, hay un bug antes
que un hallazgo:

1. **LoRA entrena menos del 1 % de los parámetros pero no es 100× más rápido.** El forward
   sigue pasando por todo el modelo. Una aceleración enorme es señal de bug, no de éxito.
2. **QLoRA ahorra memoria y pierde velocidad frente a LoRA.** Hay que descuantizar en cada
   forward.
3. **El ranking cambia con la longitud.** A secuencia corta mandan parámetros y optimizador;
   a secuencia larga, activaciones y atención. Ese cruce es el hallazgo que hace interesante
   el proyecto.

## Reproducir

### En Colab

Abre [`notebook/benchmark_coste_entrenamiento.ipynb`](notebook/benchmark_coste_entrenamiento.ipynb),
selecciona **GPU T4** y ejecuta las celdas en orden. El notebook es autónomo: escribe
`benchmark.py`, corre el barrido y enseña las gráficas.

### En local

```bash
pip install -r requirements.txt
```

```bash
python benchmark.py --model Qwen/Qwen3-0.6B
```

Para comprobar primero que arranca, sin esperar los 20 minutos:

```bash
python benchmark.py --configs lora --seq_lens 256 --steps 5
```

Opciones: `--configs full lora qlora`, `--seq_lens 256 512 1024 2048`, `--batch_size`,
`--warmup`, `--steps`, `--seed`, `--out`.

## Estructura

```
benchmark.py        el barrido completo: mide, escribe CSV/JSON y dibuja las gráficas
notebook/           notebook de Colab, 5 celdas, autónomo
tools/build_notebook.py   genera el notebook desde benchmark.py (`--check` avisa si se desincroniza)
results.csv         una fila por punto, incluidos los OOM
entorno.txt         versiones y GPU de la corrida
```

## Qué está verificado y qué no

Verificado sin GPU: la sintaxis, el graficador con series cortadas por OOM, la escritura del
CSV con filas incompletas, la salida limpia cuando no hay GPU, y los cuatro caminos de error
de `measure()` (fallo antes de crear el optimizador, OOM como `OutOfMemoryError`, OOM lanzado
como `RuntimeError` corriente, y un error que no es OOM).

**No verificado: las mediciones.** Eso necesita una GPU de verdad y es lo que produce la
corrida de Colab.

## Licencia

MIT
