"""Encode English reviews with MiniLM and predict their project labels."""

from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


BATCH_SIZE = 32
MAX_TOKENS = 128


class MiniLMEncoder:
    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, reviews: list[str]) -> np.ndarray:
        batches = []
        for start in range(0, len(reviews), BATCH_SIZE):
            tokens = self.tokenizer.encode_batch(reviews[start : start + BATCH_SIZE])
            inputs = {
                "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
                "attention_mask": np.asarray([token.attention_mask for token in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([token.type_ids for token in tokens], dtype=np.int64),
            }
            (hidden_states,) = self.session.run(["last_hidden_state"], inputs)
            mask = inputs["attention_mask"][..., None].astype(hidden_states.dtype)
            pooled = (hidden_states * mask).sum(axis=1) / mask.sum(axis=1)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            batches.append(pooled / np.maximum(norms, 1e-12))
        return np.concatenate(batches)


class MiniLMClassifier:
    def __init__(self, model_dir: Path):
        self.classifier = joblib.load(model_dir / "classifier.joblib")
        self.classes_ = self.classifier.classes_
        self.encoder = MiniLMEncoder(model_dir)

    def predict(self, reviews: list[str]) -> np.ndarray:
        return self.classifier.predict(self.encoder.encode(reviews))
