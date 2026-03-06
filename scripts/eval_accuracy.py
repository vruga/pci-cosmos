"""
Eval: Does PCI-format prompting improve answer accuracy on MORSE-500 physical reasoning?

Three conditions:
  1. Standard prompt (just answer the question)
  2. PCI prompt (reason through branches, then answer)
  3. Finetuned model + PCI prompt

Measures: accuracy on MCQ ground truth answers.
"""
import argparse, json, os, csv, re, glob, time
import torch

PCI_THEN_ANSWER_PROMPT = """Watch this video and reason through it using Physical Consequence Imagination:

<think>
1. CURRENT STATE: What is happening? Spatial relationships, velocities, object states.
2. BRANCHING FUTURES: What are 2-3 possible outcomes? Think through the physics.
3. RISK/PROBABILITY: Which outcome is most likely and why?
</think>

Now answer the question:
{question}"""

STANDARD_PROMPT = "{question}"


def extract_answer(text):
    """Extract single letter or short answer from model output."""
    text = text.strip()
    # Look for final answer patterns
    for pattern in [
        r"(?:answer is|answer:|therefore)[:\s]*([A-Za-z])\b",
        r"(?:^|\n)\s*([A-Za-z])\s*$",
        r"\b([A-Za-z])\b(?:\s*$)",
        r"^([A-Za-z])",
    ]:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).lower()
    # Last resort: last single letter in text
    letters = re.findall(r'\b([a-zA-Z])\b', text)
    return letters[-1].lower() if letters else ""


def run_inference(model, processor, video_path, question, prompt_template):
    from qwen_vl_utils import process_vision_info

    prompt = prompt_template.format(question=question)
    messages = [
        {"role": "system", "content": "You are a physical reasoning expert. Think carefully before answering."},
        {"role": "user", "content": [
            {"type": "video", "video": f"file://{os.path.abspath(video_path)}", "max_pixels": 360*420, "fps": 1.0},
            {"type": "text", "text": prompt},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    decoded = processor.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return decoded


def load_model(model_path, adapter_path=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"Loaded adapter from {adapter_path}")
    return model, processor


def run_eval(model, processor, rows, video_dir, prompt_template, output_path, condition_name):
    results = []
    # Resume
    done = set()
    if os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("condition") == condition_name:
                    done.add(r["video"])

    pending = [r for r in rows if r["video"] not in done]
    print(f"\n[{condition_name}] {len(pending)} videos to process ({len(done)} already done)")

    correct = sum(1 for r in rows if r["video"] in done and
                  any(json.loads(l)["predicted"] == r["ground_truth"].lower()
                      for l in open(output_path) if json.loads(l).get("video") == r["video"]
                      and json.loads(l).get("condition") == condition_name)
                  ) if done else 0

    for i, row in enumerate(pending):
        vpath = os.path.join(video_dir, row["video"])
        if not os.path.exists(vpath):
            continue
        print(f"  [{i+1}/{len(pending)}] {row['video'][:50]}")
        try:
            raw = run_inference(model, processor, vpath, row["question_text"], prompt_template)
            predicted = extract_answer(raw)
            gt = row["ground_truth"].lower()
            is_correct = predicted == gt
            if is_correct:
                correct += 1
            result = {
                "condition": condition_name,
                "video": row["video"],
                "question": row["question_text"][:100],
                "ground_truth": gt,
                "predicted": predicted,
                "correct": is_correct,
                "raw_output": raw[:500],
            }
            print(f"    GT={gt} Pred={predicted} {'✓' if is_correct else '✗'}")
        except Exception as e:
            result = {"condition": condition_name, "video": row["video"], "error": str(e)}
            print(f"    ERROR: {e}")

        results.append(result)
        with open(output_path, "a") as f:
            f.write(json.dumps(result) + "\n")

    total_done = len(done) + len([r for r in results if "error" not in r])
    acc = correct / total_done if total_done > 0 else 0
    print(f"  [{condition_name}] Accuracy: {correct}/{total_done} = {acc:.1%}")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/sra/models/Cosmos-Reason2-2B")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter for finetuned condition")
    parser.add_argument("--morse_csv", default="data/morse-500/test.csv")
    parser.add_argument("--video_dir", default="data/morse-500/test_videos")
    parser.add_argument("--output", default="outputs/eval_accuracy.jsonl")
    parser.add_argument("--max_videos", type=int, default=20)
    parser.add_argument("--condition", default="both", choices=["standard", "pci", "both"])
    args = parser.parse_args()

    # Load physical reasoning rows only
    rows = []
    with open(args.morse_csv) as f:
        for row in csv.DictReader(f):
            if row["category"] == "physical_reasoning":
                rows.append(row)
    rows = rows[:args.max_videos]
    print(f"Evaluating on {len(rows)} physical reasoning videos")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    model, processor = load_model(args.model, args.adapter)

    results = {}
    if args.condition in ("standard", "both"):
        results["standard"] = run_eval(model, processor, rows, args.video_dir,
                                       STANDARD_PROMPT, args.output, "standard")
    if args.condition in ("pci", "both"):
        results["pci"] = run_eval(model, processor, rows, args.video_dir,
                                  PCI_THEN_ANSWER_PROMPT, args.output, "pci")

    print("\n=== ACCURACY SUMMARY ===")
    for cond, acc in results.items():
        print(f"  {cond:20s}: {acc:.1%}")
    if "standard" in results and "pci" in results:
        delta = results["pci"] - results["standard"]
        print(f"  PCI delta          : {delta:+.1%}")

    with open(args.output.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
