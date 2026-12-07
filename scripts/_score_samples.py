"""One-off: score the built-in samples and summarize saved test scores."""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dinomac.metrics import sigmoid

base = "http://127.0.0.1:8000"
meta = json.load(urllib.request.urlopen(base + "/api/samples"))
ids = [row["id"] for row in meta["samples"]]


def post(model: str, sid: str) -> dict:
    boundary = "----b"
    data = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"sample_ids\"\r\n\r\n{sid}\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(
        base + "/api/predict",
        data=data,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return json.load(urllib.request.urlopen(req, timeout=60))


print("live samples")
for model in ("f1", "f2"):
    print(model)
    for sid in ids:
        row = post(model, sid)["results"][0]
        pre = row["preprocess"]
        print(
            sid,
            row.get("known_label"),
            f"{row['score']:.4f}",
            row["zone"],
            f"{pre['original_width']}x{pre['original_height']}",
        )


def summarize(name: str, path: str, balanced: float, strict: float) -> None:
    z = np.load(path)
    scores = sigmoid(z["logits"].reshape(-1))
    labels = z["labels"].reshape(-1).astype(int)
    print(name, "n", len(scores))
    for label, title in ((0, "real"), (1, "fake")):
        s = scores[labels == label]
        likely_real = float(np.mean(s < balanced))
        uncertain = float(np.mean((s >= balanced) & (s < strict)))
        likely_fake = float(np.mean(s >= strict))
        print(
            f"  {title} median {np.median(s):.3f} p10 {np.quantile(s, 0.1):.3f} p90 {np.quantile(s, 0.9):.3f}"
            f"  likely_real {likely_real:.3f} uncertain {uncertain:.3f} likely_fake {likely_fake:.3f}"
        )


print("saved test scores")
summarize("f1", "runs/eval/f1_cls/preds_clean.npz", 0.6151291878105429, 0.9707134889852906)
summarize("f2", "runs/eval/f2_mac/preds_clean.npz", 0.6540597984271485, 0.978847901833761)
