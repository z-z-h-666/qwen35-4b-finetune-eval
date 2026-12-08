# Copyright 2026 the LlamaFactory team.
# Licensed under the Apache License, Version 2.0 (the "License").

"""Run reproducible local Ollama behavior probes and preserve full evidence.

Repetition metrics are screening signals, not semantic judgments or validated scores.
Only the local API is contacted. Each request can override settings without saving a model.
"""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from smile_behavior_cases import CASES


FOCUSED = """根据当前这一次用户消息选择回应方式：
先回应用户说出的具体事件，以及有依据的感受或期待；不要把猜测当事实。
当用户的信息不足以继续帮助时，主动问一个贴近已知情境、容易回答的问题。
提问前检查完整对话，已经明确的原因、科目、时间和担心点不要重新问。
用户要求直接完成任务、暂时不想回答或不需要建议时，直接遵照。
不需要每次都提问，也不固定使用安慰开场。回应要推进对话，避免换词重复。
"""


def post(base, endpoint, payload):
    request = Request(
        base.rstrip("/") + endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        return urlopen(request, timeout=600)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc


def repetition_metrics(value):
    compact = re.sub(r"\s+", "", value)
    grams = [compact[i : i + 12] for i in range(max(0, len(compact) - 11))]
    sentences = [x.strip() for x in re.split(r"[。！？!?\n]+", value) if len(x.strip()) >= 8]
    counts = Counter(sentences)
    ratio = 1 - len(set(grams)) / len(grams) if grams else 0.0
    max_sentence = max(counts.values(), default=0)
    return {
        "characters": len(value),
        "duplicate_12gram_ratio": round(ratio, 4),
        "max_identical_sentence_count": max_sentence,
        "question_marks": value.count("？") + value.count("?"),
        "repetition_flag": (len(compact) >= 160 and ratio >= 0.45) or max_sentence >= 3,
    }


def run_chat(base, payload):
    content, thinking, final = [], [], {}
    start = time.monotonic()
    with post(base, "/api/chat", {**payload, "stream": True}) as response:
        for line in response:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            message = chunk.get("message", {})
            content.append(message.get("content", ""))
            thinking.append(message.get("thinking", ""))
            if chunk.get("done"):
                final = {k: v for k, v in chunk.items() if k != "message"}
                break
    if not final:
        raise RuntimeError("Ollama closed the stream without a final response")
    return "".join(content), "".join(thinking), final, round(time.monotonic() - start, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="smile:final-mixed-vision")
    parser.add_argument("--out", type=Path, default=Path("runs/ollama"))
    parser.add_argument("--think", choices=["default", "off", "on"], default="off")
    parser.add_argument("--system", choices=["deployed", "minimal", "focused"], default="deployed")
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 7, 2026])
    parser.add_argument("--case", action="append", choices=[case["id"] for case in CASES], default=[])
    parser.add_argument("--group", action="append", choices=sorted({case["group"] for case in CASES}), default=[])
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with post(args.url, "/api/show", {"model": args.model}) as response:
        snapshot = json.load(response)
    snapshot_json = json.dumps(snapshot, ensure_ascii=False, sort_keys=True)
    model_fingerprint = hashlib.sha256(snapshot_json.encode()).hexdigest()[:16]
    snapshot_path = args.out / f"model-{model_fingerprint}.json"
    if not snapshot_path.exists():
        snapshot_path.write_text(snapshot_json + "\n", encoding="utf-8")
    selected = [
        c for c in CASES if (not args.case or c["id"] in args.case) and (not args.group or c["group"] in args.group)
    ]
    if not selected:
        parser.error("No matching cases")
    output = args.out / "results.jsonl"
    previous = (
        [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] if output.exists() else []
    )
    completed = {r["run_key"] for r in previous if "error" not in r}
    failures = 0
    for seed in dict.fromkeys(args.seed):
        for case in selected:
            settings = {
                "model": args.model,
                "case": case["id"],
                "think": args.think,
                "system": args.system,
                "num_predict": args.num_predict,
                "num_ctx": args.num_ctx,
                "seed": seed,
            }
            messages = list(case["messages"])
            if args.system != "deployed":
                system = (
                    "你是一位中文助手。请自然、清晰地回应用户。"
                    if args.system == "minimal"
                    else snapshot.get("system", "") + "\n" + FOCUSED
                )
                messages = [{"role": "system", "content": system}] + messages
            payload = {
                "model": args.model,
                "messages": messages,
                "keep_alive": "10m",
                "options": {"seed": seed, "num_predict": args.num_predict, "num_ctx": args.num_ctx},
            }
            if args.think != "default":
                payload["think"] = args.think == "on"
            identity = [args.url.rstrip("/"), model_fingerprint, args.tag, case, payload]
            run_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            if run_key in completed:
                continue
            record = {
                "run_key": run_key,
                "tag": args.tag,
                "model_fingerprint": model_fingerprint,
                "settings": settings,
                "case": case,
                "request": payload,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            print(f"START {case['id']} {args.think}/{args.system} seed={seed} cap={args.num_predict}", flush=True)
            try:
                answer, thinking, final, seconds = run_chat(args.url, payload)
                record.update(
                    {
                        "answer": answer,
                        "thinking": thinking,
                        "final": final,
                        "seconds": seconds,
                        "answer_metrics": repetition_metrics(answer),
                        "thinking_metrics": repetition_metrics(thinking),
                    }
                )
                record["answer_metrics"]["empty"] = not answer.strip()
                if "exact_answer" in case:
                    record["objective_check"] = re.sub(r"[\s。.!！]", "", answer) == case["exact_answer"]
                elif "answer_contains" in case:
                    record["objective_check"] = case["answer_contains"] in answer
                print(
                    f"DONE {case['id']} {seconds}s reason={final.get('done_reason')} tokens={final.get('eval_count')} answer_chars={len(answer)} thinking_chars={len(thinking)} repeat={record['answer_metrics']['repetition_flag']}/{record['thinking_metrics']['repetition_flag']}",
                    flush=True,
                )
            except Exception as exc:
                failures += 1
                record["error"] = f"{type(exc).__name__}: {exc}"
                print("ERROR " + record["error"], flush=True)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            completed.add(run_key)
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    review = [
        "# Generated answers for manual review",
        "",
        "Automatic repetition flags are screening signals only.",
        "",
    ]
    for r in records:
        s = r["settings"]
        review += [
            f"## {s['case']} | {r['tag']} | seed {s['seed']}",
            "",
            f"Settings: think={s['think']}, system={s['system']}, cap={s['num_predict']}",
            "",
            f"Rubric: {r['case']['rubric']}",
            "",
        ]
        for message in r["case"]["messages"]:
            review += [f"{message['role']}: {message['content']}", ""]
        review += [
            "Answer:",
            "",
            r.get("answer", r.get("error", "")),
            "",
            "Metrics: "
            + json.dumps(
                {
                    "answer": r.get("answer_metrics"),
                    "thinking": r.get("thinking_metrics"),
                    "reason": r.get("final", {}).get("done_reason"),
                },
                ensure_ascii=False,
            ),
            "",
        ]
    (args.out / "answers.md").write_text("\n".join(review), encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
