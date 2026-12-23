"""Lightweight experiment CLI. Run python -m clrag.lite --help."""

import argparse
import os
from pathlib import Path
import shutil
import time

from .core import ROOT, read, write, digest, model_path
from .lite_data import select, translate_split, review_samples, validate_selection


def identity(path):
    p = Path(path)
    if p.is_dir():
        return [
            (f.name, f.stat().st_size, f.stat().st_mtime_ns)
            for f in sorted(p.iterdir())
            if f.is_file() and f.suffix in (".safetensors", ".json", ".bin", ".model")
        ]
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="轻量 CL-RAG · 300/50/60")
    parser.add_argument(
        "stage",
        choices=[
            "trial",
            "sample",
            "inventory",
            "prepare",
            "reviews",
            "fit",
            "dev",
            "test",
            "evaluate",
        ],
    )
    parser.add_argument("--split", choices=["dev", "test"], default="test", help="evaluate only")
    opts = parser.parse_args(argv)
    cfg = read(ROOT / "design/lite.json")
    out = Path(os.environ.get("LITE_RUN", ROOT / "work/lite")).resolve()
    pilot = opts.stage == "trial"
    if pilot:
        out = out.with_name(out.name + "-trial")
        cfg.update(
            questions=cfg["trial"]["questions"],
            pilot=True,
            epochs=1,
            train_distractors=cfg["trial"]["distractors"],
        )
        print("TRIAL: automatic labels, train and dev only. Exclude from report.")
    cache = Path(os.environ.get("HF_HOME", ROOT / "work/hf")).resolve()
    os.environ.setdefault("HF_HOME", str(cache))
    enc = os.environ.get("LITE_ENCODER", cfg["encoder"])
    if enc == cfg["encoder"]:
        for parent in ("/models/HuggingFace", "/model/HuggingFace", "/models", "/model"):
            local = Path(parent) / enc
            if (local / "config.json").exists():
                enc = str(local)
                break
    server = os.getenv("LITE_SERVER")
    model = os.getenv("LITE_GENERATOR") or ("local-qwen" if server else model_path("generator"))
    print(
        "Output:",
        out,
        "Encoder:",
        enc,
        "Generator:",
        model,
        "Server:",
        server or "Transformers",
        flush=True,
    )
    if opts.stage == "inventory":
        print("Generator local:", Path(model).is_dir(), "HF cache:", cache)
        print("Free GiB:", round(shutil.disk_usage(ROOT).free / 2**30, 1))
        return
    out.mkdir(parents=True, exist_ok=True)
    if opts.stage == "sample" or pilot:
        select(cfg, out)
        print("Selected:", cfg["questions"])
        if not pilot:
            return
    if not (out / "selection.json").exists():
        parser.error("Run sample first.")
    validate_selection(out, cfg)
    if opts.stage == "reviews":
        review_samples(out)
        return
    if opts.stage == "evaluate":
        from .lite_eval import summarize

        summarize(out, opts.split, cfg)
        return
    if not server and not (Path(model) / "config.json").exists():
        parser.error(
            "Set LITE_GENERATOR to a mounted Transformers model directory, or start llama-server and set LITE_SERVER/LITE_GENERATOR. No automatic generator download."
        )
    if server and not os.getenv("LITE_GENERATOR"):
        parser.error("Set LITE_GENERATOR to the exact model alias served by llama-server.")
    from .lite_backend import Storage, Chat, Vectors
    from .lite_heads import train
    from .lite_eval import run_split, fingerprint
    import torch
    import transformers

    # Include input snapshots in cache identity, including user-supplied local weights.
    backend = dict(
        encoder=enc,
        encoder_files=identity(enc),
        generator=model,
        generator_files=identity(model),
        server=server,
        config=cfg,
        selection=fingerprint(out / "selection.json"),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        shared_config=fingerprint(ROOT / "design/cl_rag.json"),
    )
    deps = [
        "core.py",
        "lite.py",
        "lite_backend.py",
        "lite_data.py",
        "lite_heads.py",
        "lite_eval.py",
        "models.py",
        "metrics.py",
    ]
    backend["code"] = {p: fingerprint(Path(__file__).with_name(p)) for p in deps}
    stamp = out / "run.json"
    if stamp.exists() and digest(read(stamp)) != digest(backend):
        parser.error("Run configuration changed. Use a fresh LITE_RUN.")
    write(stamp, backend, True)
    store = Storage(out / ("cache-" + digest(backend)[:12] + ".sqlite"))
    chat = Chat(store, model, server)
    vectors = Vectors(store, enc)

    def timed(stage, func, *args):
        start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print("Starting", stage, flush=True)
        func(*args)
        usage = dict(
            seconds=round(time.perf_counter() - start, 2),
            peak_torch_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if torch.cuda.is_available()
            else 0,
            free_GiB=round(shutil.disk_usage(out).free / 2**30, 2),
        )
        write(out / "timing" / (stage + ".json"), usage, True)
        print(stage, usage, flush=True)

    try:
        if opts.stage == "prepare" or pilot:
            if pilot:
                # Fail early if encoder download or local generator configuration is incomplete.
                timed("encoder-probe", vectors.matrix, ["Swali la majaribio"], True)
                timed("generator-probe", chat.answer, "Mji mkuu wa Kenya ni upi?", [])
            legacy = Path(os.environ.get("LITE_LEGACY", ROOT / "work/trial"))
            for split in cfg["questions"]:
                timed("translate-" + split, translate_split, out, split, chat, legacy)
            if not pilot:
                return
            review_samples(out, pilot=True)
            timed("fit", train, out, cfg, vectors)
            timed("dev", run_split, out, cfg, "dev", vectors, chat, digest(backend))
            return

        def fit_signature():
            paths = [
                "train/translations.jsonl",
                "dev/translations.jsonl",
                "review/evidence.jsonl",
                "review/facts.jsonl",
            ]
            return {p: fingerprint(out / p) for p in paths}

        if opts.stage == "fit":
            timed("fit", train, out, cfg, vectors)
            write(out / "fit_inputs.json", fit_signature(), True)
        else:
            if read(out / "fit_inputs.json") != fit_signature():
                raise ValueError("Training reviews/translations changed. Refit then rerun dev.")
            timed(opts.stage, run_split, out, cfg, opts.stage, vectors, chat, digest(backend))
    finally:
        store.db.close()


if __name__ == "__main__":
    main()
