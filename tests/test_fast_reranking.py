"""Default CPU routing uses a compact pinned ONNX model, without generative inference."""

import builtins
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.implementations import BertWordPieceTokenizer

from conftest import inventory, row
from howhard import Engine, RetrievalPipeline
from howhard import retrieval
from howhard.validation import HowHardError
from test_retrieval import ModelDouble


def reranker_tokenizer():
    """The default reranker's tokenizer, as fastembed configures it: a 512-token pair window."""
    tokenizer = BertWordPieceTokenizer(str(Path(__file__).parent / "fixtures" / "reranker-vocab.txt"), lowercase=True)._tokenizer
    tokenizer.enable_truncation(512, strategy="longest_first")
    return tokenizer


def test_default_cpu_reranker_uses_pinned_int8_weights_and_bounded_batches(project, monkeypatch):
    loaded, downloads, registrations, scored = [], [], [], []

    class CrossEncoderDouble:
        @staticmethod
        def list_supported_models():
            return []

        @staticmethod
        def add_custom_model(**kwargs):
            registrations.append(kwargs)

        def __init__(self, **kwargs):
            loaded.append(kwargs)
            self.model = SimpleNamespace(tokenizer=reranker_tokenizer())

        def rerank(self, query, documents, batch_size):
            scored.append((query, list(documents), batch_size))
            return range(len(documents))

    def download(model, **kwargs):
        downloads.append((model, kwargs))
        return "/pinned-model-cache"

    def forbidden(*args):
        raise AssertionError("The default CPU path must not load the slow Qwen reranker")

    monkeypatch.setattr(retrieval.QwenReranker, "score", forbidden)
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", CrossEncoderDouble)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    config = project(rows=[row(i, task="Y", task_text=f"Task {i}") for i in range(201)])
    pipeline = RetrievalPipeline(config.state_root, embedder=ModelDouble())
    engine = Engine(config, retrieval=pipeline)
    pending = engine.prepare("Y", "Task", native_candidates=inventory())
    trace = pending["request"]["retrieval"][0]["result"]
    assert len(trace["candidates"]) == 200 and len(pending["request"]["evidence"]) == 8
    assert "MiniLM-L-4-v2" in trace["models"]["reranker"] and "model_quantized.onnx" in trace["models"]["reranker"]
    assert downloads[0][1]["revision"] == "e8fdba61d478d042b338f7bcf7ba4e48ed7d46d7"
    assert registrations[0]["model_file"] == "onnx/model_quantized.onnx"
    assert loaded[0]["providers"] == ["CPUExecutionProvider"]
    # One pair per batch: ONNX Runtime keeps the memory of its largest batch for the process's life.
    assert loaded[0]["threads"] == 2 and scored[0][2] == 1
    assert len(scored[0][1]) == 200
    # Model and tokenizer stay resident across requests in a long-running caller.
    engine.prepare("Y", "A different task", native_candidates=inventory())
    assert len(downloads) == len(loaded) == 1


def test_qwen_option_explains_missing_optional_dependencies(tmp_path, monkeypatch):
    original = builtins.__import__
    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("optional runtime absent")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", without_torch)
    with pytest.raises(HowHardError, match=r"howhard\[qwen\]"):
        retrieval.QwenReranker(tmp_path).score("query", ["document"])


def test_reranker_pairs_texts_cut_to_its_window_so_overflow_does_not_grow_with_length(tmp_path, monkeypatch):
    scored = []

    class CrossEncoderDouble:
        @staticmethod
        def list_supported_models():
            return []

        @staticmethod
        def add_custom_model(**kwargs):
            pass

        def __init__(self, **kwargs):
            self.model = SimpleNamespace(tokenizer=reranker_tokenizer())

        def rerank(self, query, documents, batch_size):
            scored.append((query, list(documents), self.model.tokenizer))
            return range(len(documents))

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", CrossEncoderDouble)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda model, **kwargs: str(tmp_path))
    reranker = retrieval.FastEmbedReranker(tmp_path)
    counter = Tokenizer.from_str(reranker_tokenizer().to_str())
    counter.no_truncation()
    overflow = []
    for words in (3000, 30000):
        long = " ".join(f"ledger{i} reconciles statements" for i in range(words))
        reranker.score(long, [long, "a short document"])
        query, documents, tokenizer = scored[-1]
        # Each text reaches the pair at most a window long, cut from its start; short ones are untouched.
        assert long.startswith(query) and long.startswith(documents[0]) and documents[1] == "a short document"
        assert len(counter.encode(query, add_special_tokens=False).ids) == 512
        assert len(counter.encode(documents[0], add_special_tokens=False).ids) == 512
        pair = tokenizer.encode(query, documents[0])
        assert len(pair.ids) == 512
        overflow.append(len(pair.overflowing))
    # The overflowing pieces the tokenizer builds are bounded by the window, not by the texts.
    assert overflow[0] == overflow[1]


def test_fast_embedder_uses_prewarmed_env_cache_offline_and_prefers_local(tmp_path, monkeypatch):
    calls = []

    class FakeEmbedding:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))
            if kwargs.get("cache_dir") == str(tmp_path / "broken-env"):
                raise ValueError("missing model in prewarmed cache")

        def passage_embed(self, texts, batch_size=32):
            return [[1.0] * 384 for _ in texts]

    monkeypatch.setattr("fastembed.TextEmbedding", FakeEmbedding)

    local_empty = tmp_path / "empty-models"
    local_empty.mkdir()
    prewarmed = tmp_path / "prewarmed-fastembed"
    prewarmed.mkdir()
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(prewarmed))

    retrieval.FastEmbedder(local_empty).encode(["hello"])
    assert calls[-1][1]["cache_dir"] == str(prewarmed)
    assert calls[-1][1]["local_files_only"] is True

    # If the pre-warmed cache misses, fall back to the state-local cache directory.
    broken = tmp_path / "broken-env"
    broken.mkdir()
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(broken))
    retrieval.FastEmbedder(local_empty).encode(["hello"])
    assert calls[-2][1]["cache_dir"] == str(broken)
    assert calls[-1][1]["cache_dir"] == str(local_empty)
    assert "local_files_only" not in calls[-1][1]

    # When state_root/models already caches the embedder, it takes precedence over env cache.
    local_cached = tmp_path / "populated-models"
    (local_cached / "models--Qdrant--bge-small-en-v1.5-onnx-Q").mkdir(parents=True)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(prewarmed))
    retrieval.FastEmbedder(local_cached).encode(["hello"])
    assert calls[-1][1]["cache_dir"] == str(local_cached)


def test_fast_reranker_uses_prewarmed_hf_cache_offline_and_falls_back(tmp_path, monkeypatch):
    downloads = []
    revision = "a" * 40
    model = "owner/reranker"

    class CrossEncoderDouble:
        @staticmethod
        def list_supported_models():
            return []

        @staticmethod
        def add_custom_model(**kwargs):
            pass

        def __init__(self, **kwargs):
            self.model = SimpleNamespace(tokenizer=reranker_tokenizer())

        def rerank(self, query, documents, batch_size):
            return [1.0 for _ in documents]

    def fake_download(repo_id, **kwargs):
        downloads.append((repo_id, kwargs))
        if kwargs.get("cache_dir") == str(broken_hub):
            raise RuntimeError("incomplete snapshot")
        return str(tmp_path)

    hf_home = tmp_path / "hf-home"
    (hf_home / "hub" / "models--owner--reranker" / "snapshots" / revision).mkdir(parents=True)
    broken_hub = tmp_path / "broken-hub"
    (broken_hub / "models--owner--reranker" / "snapshots" / revision).mkdir(parents=True)

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", CrossEncoderDouble)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))

    local_empty = tmp_path / "empty-models"
    local_empty.mkdir()
    retrieval.FastEmbedReranker(local_empty, model=model, revision=revision).score("q", ["d"])
    assert downloads[-1][1]["cache_dir"] == str(hf_home / "hub")
    assert downloads[-1][1]["local_files_only"] is True

    # Incomplete pre-warmed hub cache falls back to state-local cache directory.
    monkeypatch.setenv("HF_HUB_CACHE", str(broken_hub))
    retrieval.FastEmbedReranker(local_empty, model=model, revision=revision).score("q", ["d"])
    assert downloads[-2][1]["cache_dir"] == str(broken_hub)
    assert downloads[-1][1]["cache_dir"] == str(local_empty)
    assert "local_files_only" not in downloads[-1][1]
