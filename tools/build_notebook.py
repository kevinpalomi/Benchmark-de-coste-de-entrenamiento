"""Genera notebook/benchmark_coste_entrenamiento.ipynb a partir de benchmark.py.

La celda 2 es un `%%writefile` con el contenido literal de benchmark.py. Generarla en
lugar de mantenerla a mano evita que el notebook y el script acaben diciendo cosas
distintas sin que nadie se entere.

    python tools/build_notebook.py            # (re)genera el notebook
    python tools/build_notebook.py --check    # falla si el notebook esta desactualizado
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINO = os.path.join(RAIZ, "notebook", "benchmark_coste_entrenamiento.ipynb")


def leer(nombre: str) -> str:
    with io.open(os.path.join(RAIZ, nombre), encoding="utf-8") as fh:
        return fh.read().rstrip("\n")


def md(texto: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": texto.strip("\n").splitlines(keepends=True)}


CELDA_1 = """
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q "transformers>=4.57" "peft>=0.14" "bitsandbytes>=0.45" accelerate matplotlib

# torch ya viene instalado en Colab con CUDA: NO lo reinstales.
"""

CELDA_3 = """
# El barrido completo: 3 configuraciones x 4 longitudes = 12 puntos, 15-25 min en una T4.
# Va imprimiendo cada punto segun lo mide.
!python benchmark.py --model Qwen/Qwen3-0.6B

# Para comprobar antes que todo arranca (unos 30 s):
# !python benchmark.py --configs lora --seq_lens 256 --steps 5
"""

CELDA_4 = """
import pandas as pd

df = pd.read_csv("results.csv")
print(df[["config", "seq_len", "status", "tokens_por_s",
          "vram_pico_gib", "vram_reservada_gib", "pct_entrenable"]].to_string(index=False))

from IPython.display import Image, display

display(Image("tokens_por_s.png"))
display(Image("vram_pico.png"))
"""

CELDA_5 = """
from google.colab import files

!zip -q bench.zip results.csv results.json entorno.txt tokens_por_s.png vram_pico.png
files.download("bench.zip")
"""


def construir() -> dict:
    celdas = [
        md("""
# Coste de entrenamiento: full FT vs LoRA vs QLoRA

Mide cuanto cuesta entrenar `Qwen3-0.6B` en una sola GPU bajo tres configuraciones,
barriendo la longitud de secuencia: **tokens por segundo** y **pico de VRAM**.

Necesita **GPU T4**. Ejecuta las celdas en orden.
La celda 2 esta generada desde `benchmark.py` con `tools/build_notebook.py`.
"""),
        md("## CELDA 1 — Instalar\n\nSi `nvidia-smi` no imprime una T4 (o similar), no tienes GPU asignada: *Entorno de ejecucion > Cambiar tipo de entorno de ejecucion > T4 GPU*. Sin GPU el benchmark se para con un mensaje, no mide nada."),
        code(CELDA_1),
        md("## CELDA 2 — `benchmark.py`"),
        code(f"%%writefile benchmark.py\n{leer('benchmark.py')}"),
        md("## CELDA 3 — Ejecutar el barrido\n\n12 puntos, unos 15-25 minutos. Los OOM se registran como resultado y el barrido continua: una serie que se corta **es** un dato, no un fallo."),
        code(CELDA_3),
        md("## CELDA 4 — Ver los resultados"),
        code(CELDA_4),
        md("## CELDA 5 — Descargar\n\nDescarga `results.csv`, `results.json`, `entorno.txt` y las dos graficas. Esos ficheros son los que se commitean en el repo: el contenido de `entorno.txt` va al README, y las graficas se enlazan desde ahi."),
        code(CELDA_5),
    ]
    return {
        "cells": celdas,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true",
                   help="no escribe: falla si el notebook esta desactualizado")
    args = p.parse_args()

    nuevo = json.dumps(construir(), ensure_ascii=False, indent=1) + "\n"

    if args.check:
        if not os.path.exists(DESTINO):
            sys.exit(f"falta {DESTINO}: ejecuta python tools/build_notebook.py")
        if io.open(DESTINO, encoding="utf-8").read() != nuevo:
            sys.exit("el notebook esta desactualizado respecto a benchmark.py: "
                     "ejecuta python tools/build_notebook.py")
        print("notebook al dia")
        return

    os.makedirs(os.path.dirname(DESTINO), exist_ok=True)
    with io.open(DESTINO, "w", encoding="utf-8") as fh:
        fh.write(nuevo)
    print(f"escrito {os.path.relpath(DESTINO, RAIZ)} "
          f"({sum(c['cell_type'] == 'code' for c in construir()['cells'])} celdas de codigo)")


if __name__ == "__main__":
    main()
