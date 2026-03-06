"""Baseline PCI inference — runs Cosmos-Reason2-2B or Qwen3-VL on video folder."""
import argparse, json, os, glob, time
from pathlib import Path

PCI_PROMPT = """Watch this video. Produce a Physical Consequence Imagination analysis:

1. CURRENT STATE: What is happening right now? Describe spatial relationships, velocities, surface conditions, and human attention/posture.
2. BRANCHING FUTURES (2-3 branches):
   - Branch A (most likely): What happens if nothing changes? Timeline, physics reasoning.
   - Branch B: What if a key variable changes?
   - Branch C (worst case): What cascade of failures is possible?
3. RISK ASSESSMENT: Probability estimate for each branch. Confidence level.
4. INTERVENTION WINDOW: Who can do what, by when, to alter the outcome?

Use <think> tags for your reasoning chain. Be specific about distances, speeds, forces, and timing."""

SYSTEM_PROMPT = "You are a physical safety reasoning assistant. You analyze videos to predict physical consequences, assess risks, and identify intervention opportunities. Think step by step."


def load_model(model_path, device="cuda"):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import torch

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    return model, processor


def process_video(video_path, model, processor):
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "video", "video": f"file://{os.path.abspath(video_path)}", "max_pixels": 360*420, "fps": 1.0},
            {"type": "text", "text": PCI_PROMPT},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to(model.device)

    output_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=True, temperature=0.7, top_p=0.9)
    input_len = inputs.input_ids.shape[1]
    return processor.decode(output_ids[0][input_len:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model")
    parser.add_argument("--videos", required=True, help="Folder of mp4 files")
    parser.add_argument("--output", default="outputs/baseline.jsonl")
    parser.add_argument("--max_videos", type=int, default=0, help="Limit number of videos (0=all)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    model, processor = load_model(args.model)

    videos = sorted(glob.glob(os.path.join(args.videos, "*.mp4")))
    if args.max_videos > 0:
        videos = videos[:args.max_videos]

    print(f"Processing {len(videos)} videos with {args.model}")
    results = []
    for i, vpath in enumerate(videos):
        print(f"[{i+1}/{len(videos)}] {os.path.basename(vpath)}")
        t0 = time.time()
        try:
            output = process_video(vpath, model, processor)
            elapsed = time.time() - t0
            result = {"video_path": vpath, "model": args.model, "raw_output": output, "elapsed_s": round(elapsed, 1), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        except Exception as e:
            result = {"video_path": vpath, "model": args.model, "error": str(e), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        results.append(result)
        with open(args.output, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"  Done in {result.get('elapsed_s', 'ERR')}s")

    print(f"\nSaved {len(results)} results to {args.output}")


if __name__ == "__main__":
    main()
