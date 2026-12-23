"""Autoprueba del ejecutable (``TranslateHub.exe --self-test``): sin red ni modelos reales."""

import asyncio
import json
import os
import socket
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


def _check_inference(root: Path) -> None:
    """Crea un modelo Marian diminuto y lo carga y ejecuta como lo hace la API."""
    import sentencepiece as spm
    from transformers import MarianConfig, MarianMTModel, MarianTokenizer

    from app.config import load_catalog
    from app.core.model_manager import COMPLETE_MARKER, ModelManager

    catalog = load_catalog()
    model_id = "autoprueba"
    catalog[model_id] = {
        "hf_name": "selftest/tiny", "type": "pair", "family": "opus-mt",
        "source_lang": "en", "target_lang": "es", "description": "autoprueba",
        "default_max_length": 16,
    }
    path = root / "selftest__tiny"
    path.mkdir()
    corpus = root / "corpus.txt"
    corpus.write_text("the cat sat on the mat\nshe went to the market today\n" * 20, "utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(path / "source"),
        vocab_size=30, hard_vocab_limit=False, minloglevel=2,
    )
    (path / "source.model").rename(path / "source.spm")
    (path / "target.spm").write_bytes((path / "source.spm").read_bytes())
    sp = spm.SentencePieceProcessor(model_file=str(path / "source.spm"))
    vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    vocab["<pad>"] = len(vocab)
    (path / "vocab.json").write_text(json.dumps(vocab), "utf-8")
    MarianTokenizer(
        source_spm=str(path / "source.spm"), target_spm=str(path / "target.spm"),
        vocab=str(path / "vocab.json"), source_lang="en", target_lang="es",
    ).save_pretrained(path)
    pad = vocab["<pad>"]
    config = MarianConfig(
        vocab_size=len(vocab), d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, pad_token_id=pad, decoder_start_token_id=pad,
        eos_token_id=vocab["</s>"], forced_eos_token_id=vocab["</s>"],
    )
    MarianMTModel(config).save_pretrained(path)
    (path / COMPLETE_MARKER).write_text("{}", "utf-8")
    ModelManager(catalog=catalog, models_dir=root).translate_batch(model_id, ["the cat"])


def _check_api() -> None:
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config("app.main:app", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for _ in range(300):
            if server.started:
                break
            time.sleep(0.1)
        with opener.open(f"http://127.0.0.1:{port}/", timeout=10) as response:
            assert json.load(response)["status"] == "ok"
    finally:
        server.should_exit = True
        thread.join(10)


async def _check_tui() -> None:
    import tui

    app = tui.TranslateHubApp()
    async with app.run_test() as pilot:
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.screen.query_one("DataTable").row_count > 0
    assert app.error is None


def self_test() -> None:
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Primero y en este orden, igual que Deploy: si numpy se cargara antes, taparía
    # una DLL que falte en sentencepiece.
    import sentencepiece  # noqa: F401, I001
    import torch  # noqa: F401
    import transformers  # noqa: F401

    print("OK librerías nativas")
    # Componentes que solo se usan al descargar o con NLLB.
    import google.protobuf  # noqa: F401
    import huggingface_hub
    import sacremoses  # noqa: F401
    from transformers import AutoTokenizer, M2M100ForConditionalGeneration, NllbTokenizer  # noqa: F401

    assert huggingface_hub.snapshot_download
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _check_inference(Path(tmp))
    print("OK inferencia")
    _check_api()
    print("OK API")
    asyncio.run(_check_tui())
    print("OK TUI")
