"""BGE-M3 ONNX 编码，沿用原 vector_search.py 的执行设置及归一化。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.config import MODEL_DIR

DIMENSIONS = 1024
MAX_TOKENS = 224
BATCH_SIZE = 6


class OnnxTextModel:
    def __init__(self, directory: Path, max_tokens: int):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {value.name for value in self.session.get_inputs()}
        self.output = self.session.get_outputs()[0].name

    def run(self, texts: list) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(texts)
        values = {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        }
        return self.session.run(
            [self.output],
            {key: values[key] for key in self.inputs},
        )[0]


@lru_cache(maxsize=2)
def get_model(directory: Path = MODEL_DIR) -> OnnxTextModel:
    return OnnxTextModel(directory, MAX_TOKENS)


def embed(texts: list[str], model_dir: Path = MODEL_DIR) -> np.ndarray:
    if not texts:
        return np.empty((0, DIMENSIONS), dtype=np.float32)
    model = get_model(model_dir)
    vectors = np.concatenate([
        model.run(texts[start:start + BATCH_SIZE])
        for start in range(0, len(texts), BATCH_SIZE)
    ])
    vectors = vectors / np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True),
        1e-9,
    )
    if vectors.shape != (len(texts), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("BGE-M3 输出必须是有限数值的1024维向量")
    return vectors
