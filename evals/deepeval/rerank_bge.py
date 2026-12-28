"""Measure local BGE on B1's four candidates and the same four plus four more."""
import json
from time import perf_counter
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from depth import ROOT, BASE, load
from download_bge import MODELS, FILES
from rank_labels import pool

RUNS = ROOT / "runs"
TIMES = RUNS / "search_latency"
OUT = RUNS / "bge_timings"


def scorer():
    import hashlib
    for _, _, name, expected in FILES:
        with (MODELS / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected model file: {name}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    model = ort.InferenceSession(str(MODELS / "model_quant.onnx"), sess_options=opts,
                                 providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512, strategy="only_second")
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def rank(query, docs):
        batch = tokenizer.encode_batch([(query, d.split("]\n", 1)[1]) for d in docs])
        features = {"input_ids": np.array([x.ids for x in batch], dtype=np.int64),
                    "attention_mask": np.array([x.attention_mask for x in batch], dtype=np.int64)}
        logits = model.run(None, features)[0].reshape(-1)
        if not np.isfinite(logits).all():
            raise ValueError("Invalid BGE scores")
        return np.argsort(-logits, kind="stable")[:4].tolist(), logits.tolist(), sum(bool(x.overflowing) for x in batch)
    return rank


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rank = scorer()
    for i in [0]+list(range(1,121)):
        n = i or 1
        dest = OUT/f"{n}.json"
        if i and dest.exists():
            continue
        baseline = load(BASE/f"case_{n}.json")
        timing = load(TIMES/f"{n}.json")
        assert timing["query"] == baseline["input"]
        groups = timing["groups"]
        output = {}
        for k in ([4,8] if n%2 else [8,4]):
            ms = 0.
            ranks = []
            for j, group in enumerate(groups):
                before = baseline["retrieval_context"][j::len(groups)]
                candidates = pool(before, group["k8"])[:k]
                start = perf_counter()
                order, scores, truncated = rank(timing["query"], candidates)
                ms += (perf_counter()-start)*1000
                ranks.append(dict(order=order, scores=scores, truncated=truncated,
                                  selected=[candidates[x] for x in order]))
            output[str(k)] = dict(ms=ms, groups=ranks)
        if i:
            dest.write_text(json.dumps(output))
        if i%10==0:
            print(i,output["4"]["ms"],output["8"]["ms"],flush=True)
