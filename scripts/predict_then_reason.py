"""
Pipeline B: Cosmos Predict2 → Cosmos Reason2
  1. Take a "before" video (risky scenario, 5-10s)
  2. Predict2 generates N future continuations (what might happen next)
  3. Reason2 analyzes each future: risk type, severity, body part, intervention
  4. Compare against recorded actual outcome

Usage:
  conda activate cosmos-predict  (for Predict2 step)
  python predict_then_reason.py --before hammer_before.mp4 --outcome hammer_outcome.mp4 --n_futures 3
"""
import argparse, json, os, sys, tempfile, subprocess

# ── Step 1: Generate futures with Predict2 ──────────────────────────────────

def generate_futures(before_video, n_futures, output_dir, checkpoint_dir, use_text_encoder=False, num_cond_frames=5):
    """Run Cosmos Predict2 to generate N future video continuations."""
    os.makedirs(output_dir, exist_ok=True)
    futures = []

    for i in range(n_futures):
        out_path = os.path.join(output_dir, f"future_{i:02d}.mp4")
        if os.path.exists(out_path):
            futures.append(out_path)
            continue

        base_ckpt = os.path.join(checkpoint_dir, "model-480p-10fps.pt")
        distilled_ckpt = os.path.join(checkpoint_dir, "base/distilled/575edf0f-d973-4c74-b52c-69929a08d0a5_ema_bf16.pt")
        dit_path = base_ckpt if os.path.exists(base_ckpt) else distilled_ckpt
        print(f"  Using checkpoint: {os.path.basename(dit_path)}")
        predict2_python = os.environ.get("PREDICT2_PYTHON", "python")
        predict2_script = os.environ.get("PREDICT2_SCRIPT", "Cosmos-Predict2/examples/video2world.py")
        cmd = [
            predict2_python,
            predict2_script,
            "--dit_path", dit_path,
            "--input_path", before_video,
            "--prompt", "Continue this physical scenario naturally. Show what happens next with the tools and hands.",
            "--save_path", out_path,
            "--num_conditional_frames", str(num_cond_frames),
            "--seed", str(42 + i),
            "--model_size", "2B",
            "--resolution", "480",
            "--fps", "10",
            "--disable_guardrail",
            "--disable_prompt_refiner",
        ] + ([] if use_text_encoder else ["--no_text_encoder"]) + [
        ]
        print(f"  Generating future {i+1}/{n_futures}...")
        env = os.environ.copy()
        checkpoints_dir = os.environ.get("COSMOS_CHECKPOINTS_DIR", "checkpoints")
        env["COSMOS_PREDICT2_ARGS"] = f"--checkpoints {checkpoints_dir}"
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        if result.returncode == 0 and os.path.exists(out_path):
            futures.append(out_path)
            print(f"  Saved: {out_path}")
        else:
            print(f"  WARNING: future {i} failed (rc={result.returncode})")
            print(f"  STDERR: {result.stderr[-1000:]}")
            print(f"  STDOUT: {result.stdout[-500:]}")

    return futures


# ── Step 2: Reason2 analyzes each future ────────────────────────────────────

RISK_PROMPT = """Analyze this video carefully.

<think>
1. What physical scenario is shown?
2. What risk or injury is present or developing?
3. What body parts are at risk and how?
4. What is the severity (minor/moderate/severe/critical)?
5. What specific intervention could prevent or reduce harm, and within what timeframe?
</think>

Provide your risk assessment:
- RISK TYPE: (e.g., blunt force, laceration, fall, burn, crush)
- BODY PART AT RISK: (specific)
- SEVERITY: minor/moderate/severe/critical
- TIME TO EVENT: estimated seconds until harm occurs (or "already occurred")
- INTERVENTION: specific action, by whom, within what time window
- CONFIDENCE: low/medium/high"""


def analyze_with_reason2(video_path, model_path, processor):
    """Run Cosmos Reason2 on a video and return risk assessment."""
    from qwen_vl_utils import process_vision_info
    import qwen_vl_utils.vision_process as vp
    vp.VIDEO_READER_BACKENDS_ORDER = ["decord", "torchvision", "opencv"]
    import torch

    messages = [
        {"role": "system", "content": "You are a physical safety expert. Analyze videos for risk."},
        {"role": "user", "content": [
            {"type": "video", "video": f"file://{os.path.abspath(video_path)}",
             "max_pixels": 360*420, "fps": 2.0},
            {"type": "text", "text": RISK_PROMPT},
        ]},
    ]

    model, proc = processor
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = proc(text=[text], images=image_inputs, videos=video_inputs,
                  padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    return proc.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def load_reason2(model_path, adapter_path=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import torch
    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    if adapter_path:
        from peft import PeftModel
        print(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print("Adapter merged.")
    return model, proc


# ── Step 3: Score against actual outcome ────────────────────────────────────

def score_prediction(before_analysis, futures_analyses, outcome_video, outcome_description):
    """Simple scoring: print everything for human review."""
    print("\n" + "="*70)
    print("RISK PREDICTION RESULTS")
    print("="*70)

    print("\n--- BEFORE CLIP ANALYSIS ---")
    print(before_analysis)

    for i, (fpath, analysis) in enumerate(futures_analyses):
        print(f"\n--- PREDICTED FUTURE {i+1} ({os.path.basename(fpath)}) ---")
        print(analysis)

    print(f"\n--- ACTUAL OUTCOME ---")
    print(f"Outcome video: {outcome_video}")
    print(f"Description: {outcome_description}")
    print("\nScore manually:")
    print("  1. Did Reason2 identify the correct risk type from the before clip?")
    print("  2. Did any predicted future visually resemble the actual outcome?")
    print("  3. Was the intervention window physically realistic?")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, help="Before clip mp4")
    parser.add_argument("--outcome", default=None, help="Actual outcome clip mp4")
    parser.add_argument("--outcome_desc", default="", help="Text description of what actually happened")
    parser.add_argument("--n_futures", type=int, default=3, help="Number of Predict2 futures to generate")
    parser.add_argument("--reason2", default="/home/sra/models/Cosmos-Reason2-2B", help="Reason2 model path")
    parser.add_argument("--predict2_ckpt", default="/home/sra/models/Cosmos-Predict2-2B", help="Predict2 checkpoint dir")
    parser.add_argument("--output", default="outputs/predict_reason_results.json")
    parser.add_argument("--skip_predict2", action="store_true", help="Skip Predict2 (Reason2 only on before clip)")
    parser.add_argument("--use_text_encoder", action="store_true", help="Use T5-11B text encoder (requires download)")
    parser.add_argument("--num_cond_frames", type=int, default=5, choices=[1, 5], help="Conditioning frames for Predict2")
    parser.add_argument("--adapter", default=None, help="Path to PCI LoRA adapter for Reason2")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    futures_dir = os.path.join("outputs", "futures_" + os.path.basename(args.before).replace(".mp4",""))

    # Load Reason2 once
    print("Loading Cosmos Reason2...")
    processor = load_reason2(args.reason2, adapter_path=args.adapter)

    # Analyze before clip directly
    print("\nAnalyzing BEFORE clip with Reason2...")
    before_analysis = analyze_with_reason2(args.before, args.reason2, processor)

    # Generate and analyze futures
    futures_analyses = []
    if not args.skip_predict2:
        print(f"\nGenerating {args.n_futures} futures with Cosmos Predict2...")
        futures = generate_futures(args.before, args.n_futures, futures_dir, args.predict2_ckpt,
                                   use_text_encoder=args.use_text_encoder, num_cond_frames=args.num_cond_frames)
        print(f"\nAnalyzing {len(futures)} predicted futures with Reason2...")
        for fpath in futures:
            print(f"  Analyzing {os.path.basename(fpath)}...")
            analysis = analyze_with_reason2(fpath, args.reason2, processor)
            futures_analyses.append((fpath, analysis))
    else:
        print("Skipping Predict2 (--skip_predict2 flag set)")

    # Score
    score_prediction(before_analysis, futures_analyses, args.outcome or "not provided", args.outcome_desc)

    # Save results
    results = {
        "before_clip": args.before,
        "before_analysis": before_analysis,
        "futures": [{"path": p, "analysis": a} for p, a in futures_analyses],
        "outcome_clip": args.outcome,
        "outcome_desc": args.outcome_desc,
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
