"""Offline tests. All generated weights, labels and answers are temporary fixtures."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from clrag import lite
from clrag.core import ROOT, ABSTAIN, read, rows, write
from clrag.lite_backend import Chat, Storage, Vectors
from clrag.lite_data import select, validate_selection, translate_split, review_samples
from clrag.lite_eval import choose, run_split, summarize
from clrag.lite_heads import train


class TemporaryRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.cfg = read(ROOT / "design/lite.json")
        self.store = Storage(self.path / "cache.sqlite")
        self.addCleanup(self.store.db.close)
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)


class TestLite(TemporaryRun):
    def test_sampling_and_tamper_check(self):
        select(self.cfg, self.path)
        snapshot = read(self.path / "selection.json")
        self.assertEqual([len(x["qids"]) for x in snapshot.values()], [300, 50, 60])
        self.assertEqual([len(x["sources"]) for x in snapshot.values()], [456, 165, 357])
        select(self.cfg, self.path)
        self.assertEqual(snapshot, read(self.path / "selection.json"))
        write(self.path / "dev/docs.jsonl", [])
        with self.assertRaises(ValueError):
            validate_selection(self.path, self.cfg)

    def test_rewrite_and_refusal(self):
        row = dict(
            initial="x", support=0.2, initial_ms=10, rewrite="y", rewrite_support=0.8, rewrite_ms=5
        )
        self.assertEqual(choose(row, 0.2)["calls"], 1)
        self.assertEqual(choose(row, 0.7)["answer"], "y")
        self.assertEqual(choose(row, 0.9)["answer"], ABSTAIN)
        self.assertEqual(choose(row, 0.9)["calls"], 2)

    def test_gguf_budget_and_cache(self):
        chat = Chat(self.store, "fixture", "http://localhost:8080/v1")

        def respond(req, timeout):
            payload = json.loads(req.data)
            if req.full_url.endswith("/tokenize"):
                result = dict(tokens=payload["content"].split())
            else:
                self.assertTrue(req.full_url.endswith("/v1/chat/completions"))
                self.assertEqual(payload["temperature"], 0)
                result = dict(choices=[dict(message=dict(content="Kenya"))])
            return io.BytesIO(json.dumps(result).encode())

        with patch("clrag.lite_backend.urlopen", side_effect=respond) as mock:
            docs = chat.context([dict(text="a b c d e")] * 3, 9)
            self.assertEqual([d["text"] for d in docs], ["a b c"] * 3)
            self.assertEqual(chat.answer("q", docs)[0], "Kenya")
            count = mock.call_count
            self.assertEqual(chat.answer("q", docs)[0], "Kenya")
            self.assertEqual(mock.call_count, count)

    def test_local_transformers(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (
            PreTrainedTokenizerFast,
            XLMRobertaConfig,
            XLMRobertaModel,
            Qwen3Config,
            Qwen3ForCausalLM,
        )

        vocabulary = ["<s>", "<pad>", "</s>", "<unk>", "Kenya", "Swali", "query", "passage"]
        tk = Tokenizer(models.WordLevel(dict(zip(vocabulary, range(8))), unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tk,
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
            model_input_names=["input_ids", "attention_mask"],
        )
        tok.chat_template = "{% for message in messages %}{{ message.content }} {% endfor %}Kenya"
        common = dict(
            vocab_size=8,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
        enc, gen = self.path / "enc", self.path / "gen"
        XLMRobertaModel(XLMRobertaConfig(**common)).save_pretrained(enc)
        model = Qwen3ForCausalLM(Qwen3Config(**common, num_key_value_heads=2, head_dim=8))
        model.generation_config.forced_bos_token_id = 4
        model.save_pretrained(gen)
        tok.save_pretrained(enc)
        tok.save_pretrained(gen)
        with patch("clrag.lite_backend.DEVICE", "cpu"):
            vectors = Vectors(self.store, str(enc))
            matrix = vectors.matrix(["Kenya", "Swali"])
            np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
            np.testing.assert_array_equal(
                Vectors(self.store, str(enc)).matrix(["Kenya"]), matrix[:1]
            )
            chat = Chat(self.store, str(gen))
            self.assertEqual(chat.context([dict(text="Kenya Kenya")], 1)[0]["text"], "Kenya")
            # Constrain a tiny model's output so random special tokens cannot cause an empty reply.
            original = Qwen3ForCausalLM.generate

            def constrained(instance, **kwargs):
                return original(instance, prefix_allowed_tokens_fn=lambda *args: [4], **kwargs)

            with patch.object(Qwen3ForCausalLM, "generate", constrained):
                self.assertEqual(chat.complete("Swali", "Kenya", 1), "Kenya")

    def test_trial_entrypoint(self):
        env = dict(
            LITE_RUN=str(self.path / "lite"),
            LITE_SERVER="http://localhost:8080/v1",
            LITE_GENERATOR="fixture",
            LITE_LEGACY=str(self.path / "old"),
        )
        with (
            patch.dict(os.environ, env),
            patch("clrag.lite_backend.Chat", FixtureChat),
            patch("clrag.lite_backend.Vectors", FixtureVectors),
        ):
            lite.main(["trial"])
        run = self.path / "lite-trial"
        self.assertFalse((self.path / "lite").exists())
        self.assertFalse((run / "test").exists())
        self.assertEqual(len(rows(run / "train/questions.jsonl")), 30)
        self.assertEqual(len(rows(run / "dev/questions.jsonl")), 10)
        self.assertTrue(read(run / "dev/metrics.json")["trial"])
        self.assertEqual(len(read(run / "history.json")["encoder"]), 1)
        self.assertTrue((run / "timing/dev.json").exists())

    def test_train_calibrate_and_blind_review(self):
        cfg = dict(self.cfg, questions=dict(train=12, dev=5, test=5), epochs=1, train_distractors=5)
        data = self.path / "fixture"
        for split in cfg["questions"]:
            docs, questions = [], []
            for i in range(18):
                key = f"{split}{i}"
                answer = str(1980 + i)
                docs.append(dict(doc_id=key, text=f"{key} mwaka {answer}"))
                questions.append(
                    dict(
                        qid=key,
                        question_sw=f"Mwaka {key}?",
                        references=[dict(doc_id=key, answer_sw=answer)],
                    )
                )
            write(data / (split + "_docs.jsonl"), docs)
            write(data / (split + "_qa.jsonl"), questions)
        select(cfg, self.path, data)
        chat, vectors = FixtureChat(), FixtureVectors()
        for split in cfg["questions"]:
            translate_split(self.path, split, chat, self.path / "missing")
        review_samples(self.path)
        for name in ["facts", "evidence"]:
            file = self.path / "review" / (name + ".jsonl")
            items = rows(file)
            for item in items:
                if name == "facts":
                    self.assertIsNone(item["label"])
                    item["label"] = item["proposed"]
                else:
                    item["support"] = True
            write(file, items)
        train(self.path, cfg, vectors)
        history = read(self.path / "history.json")
        for head in ["encoder", "reranker", "verifier"]:
            self.assertTrue(np.isfinite(history[head][0]["loss"]))
        run_split(self.path, cfg, "dev", vectors, chat, "v1")
        with self.assertRaises(ValueError):
            run_split(self.path, cfg, "test", vectors, chat, "v2")
        run_split(self.path, cfg, "test", vectors, chat, "v1")
        folder = self.path / "test"
        for ranks in rows(folder / "rankings.jsonl"):
            self.assertCountEqual(ranks["before"], ranks["after"])
            self.assertEqual(len({x.split("/")[0] for x in ranks["before"]}), 10)
        ballots = rows(folder / "blind.jsonl")
        self.assertTrue(all("group" not in b and b["references"] and b["qid"] for b in ballots))
        for b in ballots:
            b.update(fact="wrong", support="insufficient" if b["evidence"] else None)
        write(folder / "adjudicated.jsonl", ballots[:1])
        summarize(self.path, "test", cfg)
        self.assertIsNone(read(folder / "metrics.json")["groups"]["A"]["hallucination"])
        write(folder / "adjudicated.jsonl", ballots)
        summarize(self.path, "test", cfg)
        report = read(folder / "metrics.json")
        self.assertEqual(report["pending_reviews"], 0)
        self.assertEqual(report["groups"]["A"]["hallucination"], 1)
        self.assertEqual(report["groups"]["A"]["accuracy"], 0)


class FixtureChat:
    def __init__(self, *args):
        pass

    def translate(self, text):
        return "EN " + text

    def context(self, docs, budget):
        return docs

    def answer(self, question, docs, previous=None):
        return ("fixture" if previous is None else "revision"), 1.0


class FixtureVectors:
    def __init__(self, *args):
        pass

    def matrix(self, texts, query=False):
        import hashlib

        matrix = np.array(
            [list(hashlib.sha256(t.encode()).digest()) for t in texts], dtype="float32"
        )
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


if __name__ == "__main__":
    unittest.main()
