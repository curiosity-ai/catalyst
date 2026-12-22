"""
Labels paragraphs of the Thai Wikipedia with where their sentences end, to train Catalyst's own small model on
(Catalyst.Training --thaisentences <output directory>). Uses SaT, a large multilingual neural model:
https://github.com/segment-any-text/wtpsplit (MIT license).

    pip install numpy onnxruntime "tokenizers<1"
    curl -LO https://huggingface.co/segment-any-text/sat-3l-sm/resolve/main/model_optimized.onnx
    curl -LO https://huggingface.co/FacebookAI/xlm-roberta-base/resolve/main/tokenizer.json
    python label_thai_sentences.py model_optimized.onnx tokenizer.json <output directory> [articles]

Writes one [text, [log-odds that a sentence ends at each space]] per line.
"""
import json, os, re, sys, urllib.request
import numpy as np, onnxruntime
from tokenizers import Tokenizer

WINDOW = 510
ROWS = "https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.th&split=train&offset={}&length=100"
ARTICLES = 155000  # about as many as the Thai Wikipedia has


def paragraphs(offset):
    with urllib.request.urlopen(ROWS.format(offset), timeout=60) as response:
        articles = [row["row"]["text"] for row in json.load(response)["rows"]]
    for article in articles:
        for p in re.split(r"\n+", article):
            if len(p) > 150 and p.count(" ") > 4 and sum("\u0e00" <= c <= "\u0e7f" for c in p) > 0.6 * len(p):
                yield re.sub(r"\s+", " ", p)[:3000]


def label(session, tokenizer, text):
    encoded = tokenizer.encode(text)
    ids = np.array([encoded.ids])
    total, count, start = np.zeros(ids.shape[1]), np.zeros(ids.shape[1]), 0
    while True:
        window = ids[:, start:start + WINDOW]
        logits = session.run(None, {"input_ids": window, "attention_mask": np.ones(window.shape, np.float16)})[0]
        total[start:start + WINDOW] += logits[0, :, 0].astype(float)
        count[start:start + WINDOW] += 1
        if start + WINDOW >= ids.shape[1]:
            break
        start += WINDOW // 2

    best = {}
    for (begin, end), score in zip(encoded.offsets, total / count):
        for i in range(begin, end):
            best[i] = max(best.get(i, -99), score)
    return [round(float(max(best.get(i - 1, -99), best.get(i, -99))), 2) for i, c in enumerate(text) if c == " "]


def main(model, tokenizer, output, articles=11500):
    session, tokenizer = onnxruntime.InferenceSession(model), Tokenizer.from_file(tokenizer)
    os.makedirs(output, exist_ok=True)
    with open(os.path.join(output, "wikipedia.jsonl"), "w", encoding="utf8") as f:
        for offset in range(0, ARTICLES, ARTICLES * 100 // int(articles)):
            for text in paragraphs(offset):
                f.write(json.dumps([text, label(session, tokenizer, text)], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
