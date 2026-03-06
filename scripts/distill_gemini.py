"""Distill PCI training data from videos using Gemini 2.5 Flash (free tier)."""
import argparse, json, os, glob, time, sys
from pathlib import Path

PCI_PROMPT = """You are a physical safety reasoning expert. Watch this video carefully and produce a Physical Consequence Imagination (PCI) analysis.

1. CURRENT STATE: What is happening right now? Describe spatial relationships, velocities, surface conditions, and human attention/posture. Be specific about distances and positions.

2. BRANCHING FUTURES (exactly 3 branches):
   - Branch A (most likely, >50%): What happens if nothing changes? Give a timeline with physics reasoning.
   - Branch B (alternative, 20-40%): What if a key variable changes? Specify which variable.
   - Branch C (worst case, <20%): What cascade of failures is possible? Describe the chain.

3. RISK ASSESSMENT: Probability estimate for each branch. State your confidence level (low/medium/high) and why.

4. INTERVENTION WINDOW: Who can do what, by when, to alter the outcome? Be specific about timing — "within 2 seconds" not "soon".

<think>
Use this section for your step-by-step physics reasoning. Consider:
- Gravity, friction, momentum, inertia
- Human reaction times (~250ms for visual stimuli)
- Object weights, surface materials, grip strength
- Sight lines and attention direction
</think>

Then provide your structured PCI analysis outside the think tags."""


def upload_and_process(client, video_path, model_name="gemini-2.5-flash"):
    """Upload video and get PCI analysis."""
    print(f"  Uploading {os.path.basename(video_path)}...")
    uploaded = client.files.upload(file=video_path)

    # Wait for processing
    while uploaded.state.name == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)

    if uploaded.state.name == "FAILED":
        raise RuntimeError(f"Video processing failed: {uploaded.state.name}")

    print(f"  Generating PCI analysis...")
    response = client.models.generate_content(
        model=model_name,
        contents=[uploaded, PCI_PROMPT],
    )

    # Clean up uploaded file
    try:
        client.files.delete(name=uploaded.name)
    except Exception:
        pass

    return response.text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, help="Folder of mp4 files")
    parser.add_argument("--output", default="data/train/teacher_outputs.jsonl")
    parser.add_argument("--api_key", default=None, help="Gemini API key (or set GEMINI_API_KEY env)")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    parser.add_argument("--max_videos", type=int, default=0)
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds between requests (rate limit)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set GEMINI_API_KEY env var or pass --api_key")
        sys.exit(1)

    from google import genai
    client = genai.Client(api_key=api_key)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    videos = sorted(glob.glob(os.path.join(args.videos, "*.mp4")))
    if args.max_videos > 0:
        videos = videos[:args.max_videos]

    # Resume support — only skip successfully processed videos
    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                rec = json.loads(line)
                if "error" not in rec:
                    done.add(rec["video_path"])
        print(f"Resuming — {len(done)} successfully processed, will retry errors")

    videos = [v for v in videos if os.path.abspath(v) not in done]
    print(f"Processing {len(videos)} videos with {args.model}")

    for i, vpath in enumerate(videos):
        vpath_abs = os.path.abspath(vpath)
        print(f"[{i+1}/{len(videos)}] {os.path.basename(vpath)}")
        try:
            output = upload_and_process(client, vpath_abs, args.model)
            result = {
                "video_path": vpath_abs,
                "model": args.model,
                "raw_output": output,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            print(f"  OK — {len(output.split())} words")
        except Exception as e:
            result = {
                "video_path": vpath_abs,
                "model": args.model,
                "error": str(e),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            print(f"  ERROR: {e}")

        with open(args.output, "a") as f:
            f.write(json.dumps(result) + "\n")

        if i < len(videos) - 1:
            time.sleep(args.delay)

    print(f"\nDone. Results in {args.output}")


if __name__ == "__main__":
    main()
