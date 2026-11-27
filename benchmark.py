"""Coste de entrenamiento de un LLM pequeno en una sola GPU.

Compara full fine-tuning, LoRA y QLoRA sobre el mismo modelo y los mismos
datos, barriendo la longitud de secuencia.
"""
import argparse, csv, gc, json, os, statistics, sys, time

CONFIGS = ["full", "lora", "qlora"]


def env_report():
    import torch, transformers
    lines = [
        f"python          {sys.version.split()[0]}",
        f"torch           {torch.__version__}",
        f"transformers    {transformers.__version__}",
    ]
    for mod in ("peft", "bitsandbytes", "accelerate"):
        try:
            lines.append(f"{mod:15} {__import__(mod).__version__}")
        except Exception:
            lines.append(f"{mod:15} no instalado")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu             {p.name}")
        lines.append(f"vram total      {p.total_memory / 1024**3:.1f} GiB")
        lines.append(f"capability      {p.major}.{p.minor}")
        lines.append(f"bf16            {torch.cuda.is_bf16_supported()}")
    else:
        lines.append("gpu             NINGUNA (los resultados no valen)")
    return "\n".join(lines)


def free_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def build_model(cfg, model_name, seed):
    """Devuelve (modelo, n_entrenables, n_total) para la configuracion dada."""
    import torch
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if cfg == "qlora":
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qc, device_map={"": 0})
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map={"": 0})

    if cfg in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.train()
    model.config.use_cache = False
    return model, trainable, total


def measure(cfg, model_name, seq_len, batch_size, warmup, steps, seed):
    """Un punto del barrido. Devuelve dict de resultados, o status OOM/ERROR."""
    import torch
    free_cuda()
    torch.cuda.reset_peak_memory_stats()

    row = {"config": cfg, "seq_len": seq_len, "batch_size": batch_size}
    model = None
    try:
        model, trainable, total = build_model(cfg, model_name, seed)
        row["params_entrenables"] = trainable
        row["params_total"] = total
        row["pct_entrenable"] = round(100 * trainable / total, 4)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4)

        vocab = int(model.config.vocab_size)
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.randint(0, vocab, (batch_size, seq_len), generator=g).to("cuda")
        mask = torch.ones_like(ids)

        def one_step():
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=ids, attention_mask=mask, labels=ids)
            out.loss.backward()
            opt.step()

        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize()

        durations = []
        for _ in range(steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            one_step()
            torch.cuda.synchronize()          # <- sin esto se mide el encolado
            durations.append(time.perf_counter() - t0)

        mean_s = statistics.mean(durations)
        row["status"] = "ok"
        row["s_por_paso"] = round(mean_s, 5)
        row["s_por_paso_std"] = round(
            statistics.stdev(durations) if len(durations) > 1 else 0.0, 5)
        row["tokens_por_s"] = round(batch_size * seq_len / mean_s, 1)
        row["vram_pico_gib"] = round(
            torch.cuda.max_memory_allocated() / 1024**3, 3)
        # Lo que el asignador le pidio de verdad al driver. Es el numero que hay que
        # comparar con los 16 GiB de la T4: max_memory_allocated() no cuenta los bloques
        # cacheados ni el contexto CUDA, asi que se queda corto para saber si cabe.
        row["vram_reservada_gib"] = round(
            torch.cuda.max_memory_reserved() / 1024**3, 3)

    except torch.cuda.OutOfMemoryError:
        row["status"] = "OOM"
    except Exception as e:                     # bnb ausente, etc.
        # Algunos kernels y bitsandbytes lanzan el OOM como RuntimeError normal, que no
        # es OutOfMemoryError. Sin esto esos puntos salen como ERROR y no como OOM.
        if "out of memory" in str(e).lower():
            row["status"] = "OOM"
        else:
            row["status"] = "ERROR"
            row["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        # El optimizador guarda exp_avg y exp_avg_sq: el doble que los parametros
        # entrenables. Si no se sueltan aqui siguen referenciados desde este marco y
        # empty_cache() no puede devolver esa memoria al driver.
        model = opt = ids = mask = None
        free_cuda()
    return row


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        print("sin filas validas, no se dibuja nada")
        return
    configs = sorted({r["config"] for r in ok})

    for metric, ylabel, fname in [
        ("tokens_por_s", "tokens / segundo", "tokens_por_s.png"),
        ("vram_pico_gib", "pico de VRAM (GiB)", "vram_pico.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
        for cfg in configs:
            pts = sorted((r["seq_len"], r[metric])
                         for r in ok if r["config"] == cfg)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        marker="o", label=cfg)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("longitud de secuencia (tokens)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " según longitud de secuencia")
        ax.grid(alpha=.25, linewidth=.6)
        ax.legend(title="configuración")
        fig.tight_layout()
        path = os.path.join(out_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        print("grafica ->", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    p.add_argument("--seq_lens", nargs="+", type=int,
                   default=[256, 512, 1024, 2048])
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=".")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    report = env_report()
    print(report, "\n")
    with open(os.path.join(a.out, "entorno.txt"), "w") as f:
        f.write(report + "\n")

    import torch
    if not torch.cuda.is_available():
        # Sin esto el primer punto revienta dentro de reset_peak_memory_stats() con un
        # AttributeError de torch._C que no dice nada.
        sys.exit("Sin GPU no hay nada que medir. En Colab: Entorno de ejecucion > "
                 "Cambiar tipo de entorno de ejecucion > T4 GPU.")

    rows = []
    for cfg in a.configs:
        for sl in a.seq_lens:
            print(f"-> {cfg:6} seq_len={sl:<5}", end=" ", flush=True)
            r = measure(cfg, a.model, sl, a.batch_size,
                        a.warmup, a.steps, a.seed)
            rows.append(r)
            if r["status"] == "ok":
                print(f"{r['tokens_por_s']:>9.1f} tok/s   "
                      f"{r['vram_pico_gib']:>6.2f} GiB   "
                      f"±{r['s_por_paso_std']*1000:.1f} ms")
            else:
                print(r["status"], r.get("error", ""))

    cols = ["config", "seq_len", "batch_size", "status", "tokens_por_s",
            "vram_pico_gib", "vram_reservada_gib", "s_por_paso", "s_por_paso_std",
            "params_entrenables", "params_total", "pct_entrenable", "error"]
    csv_path = os.path.join(a.out, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\ncsv ->", csv_path)

    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    plot(rows, a.out)


if __name__ == "__main__":
    main()
