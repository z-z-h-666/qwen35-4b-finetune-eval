"""Print metrics from the JSONL archives or a fresh evaluation run."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def summarize_ollama(rows):
    latest = {}
    for index, row in enumerate(rows):
        key = row.get("run_key", index)
        if key not in latest or "error" not in row or "error" in latest[key]:
            latest[key] = row

    groups = defaultdict(list)
    for row in latest.values():
        settings = row["settings"]
        fields = ("model", "think", "system", "num_predict", "num_ctx")
        identity = (row["tag"], row.get("model_fingerprint"), *(settings[field] for field in fields))
        groups[identity].append(row)

    for (tag, fingerprint, model, think, system, budget, context), records in groups.items():
        successful = [row for row in records if "error" not in row]
        yield {
            "tag": tag,
            "model": model,
            "model_fingerprint": fingerprint,
            "think": think,
            "system": system,
            "num_predict": budget,
            "num_ctx": context,
            "requests": len(records),
            "scenarios": len({row["settings"]["case"] for row in records}),
            "seeds": sorted({row["settings"]["seed"] for row in records}),
            "errors": len(records) - len(successful),
            "empty": sum(
                row["answer_metrics"].get("empty", not row.get("answer", "").strip()) for row in successful
            ),
            "finish_reasons": dict(Counter(row["final"].get("done_reason") for row in successful)),
            "repetition_flags": sum(row["answer_metrics"]["repetition_flag"] for row in successful),
        }


def summarize_scales(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scale"]].append(row)
    for scale, records in sorted(groups.items()):
        yield {
            "scale": scale,
            "scenarios": len({row["case"]["id"] for row in records}),
            "mean_tokens": round(mean(row["tokens"] for row in records), 1),
            "empty": sum(not row["answer"].strip() for row in records),
            "finish_reasons": dict(Counter(row["finish_reason"] for row in records)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ollama", "hf"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        parser.error("No rows in the input file")
    summary = summarize_ollama(rows) if args.kind == "ollama" else summarize_scales(rows)
    print(json.dumps(list(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
