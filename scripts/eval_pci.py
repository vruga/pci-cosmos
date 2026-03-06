"""Evaluate base vs finetuned model on PCI task — automated metrics."""
import argparse, json, re, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict


PHYSICS_TERMS = {"velocity", "acceleration", "momentum", "friction", "gravity", "force",
                 "mass", "weight", "torque", "inertia", "kinetic", "potential",
                 "trajectory", "impact", "collision", "equilibrium", "pressure",
                 "displacement", "angular", "centripetal", "normal force", "tension"}


def compute_metrics(text):
    text_lower = text.lower()
    has_branches = bool(re.search(r"branch\s*[abc]", text_lower))
    has_risk = bool(re.search(r"risk|probability|likelihood|chance|confident", text_lower))
    has_intervention = bool(re.search(r"intervention|prevent|avoid|stop|act now|before", text_lower))
    has_think = "<think>" in text_lower
    physics_count = sum(1 for t in PHYSICS_TERMS if t in text_lower)
    quant_estimates = len(re.findall(r"\d+\.?\d*\s*(second|meter|m/s|kg|mph|km/h|feet|inch|cm|mm|percent|%)", text_lower))
    word_count = len(text.split())
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    think_len = len(think_match.group(1).split()) if think_match else 0

    return {
        "has_branches": has_branches,
        "has_risk_assessment": has_risk,
        "has_intervention": has_intervention,
        "has_think_chain": has_think,
        "physics_term_count": physics_count,
        "quantitative_estimates": quant_estimates,
        "word_count": word_count,
        "think_chain_words": think_len,
        "structure_score": sum([has_branches, has_risk, has_intervention, has_think]) / 4.0,
    }


def load_results(path):
    results = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if "error" not in rec and rec.get("raw_output"):
                rec["metrics"] = compute_metrics(rec["raw_output"])
                results.append(rec)
    return results


def aggregate(results):
    agg = defaultdict(list)
    for r in results:
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float, bool)):
                agg[k].append(float(v))
    return {k: round(sum(v)/len(v), 3) for k, v in agg.items()}


def plot_comparison(agg_base, agg_ft, output_path):
    metrics = sorted(set(agg_base.keys()) & set(agg_ft.keys()))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, m in enumerate(metrics[:6]):
        ax = axes[i]
        vals = [agg_base.get(m, 0), agg_ft.get(m, 0)]
        bars = ax.bar(["Base", "Finetuned"], vals, color=["#4a90d9", "#e85d75"])
        ax.set_title(m.replace("_", " ").title(), fontsize=10)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{v:.2f}", ha="center", fontsize=9)

    plt.suptitle("PCI Evaluation: Base vs Finetuned", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Chart saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base model outputs JSONL")
    parser.add_argument("--finetuned", required=True, help="Finetuned model outputs JSONL")
    parser.add_argument("--output_dir", default="outputs/eval")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    base_results = load_results(args.base)
    ft_results = load_results(args.finetuned)

    agg_base = aggregate(base_results)
    agg_ft = aggregate(ft_results)

    print("\n=== EVALUATION RESULTS ===\n")
    print(f"{'Metric':<30} {'Base':>10} {'Finetuned':>10} {'Delta':>10}")
    print("-" * 62)
    for k in sorted(agg_base.keys()):
        b, f = agg_base.get(k, 0), agg_ft.get(k, 0)
        delta = f - b
        sign = "+" if delta > 0 else ""
        print(f"{k:<30} {b:>10.3f} {f:>10.3f} {sign}{delta:>9.3f}")

    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump({"base": agg_base, "finetuned": agg_ft}, f, indent=2)

    plot_comparison(agg_base, agg_ft, os.path.join(args.output_dir, "comparison.png"))

    # Per-video detail
    with open(os.path.join(args.output_dir, "per_video.jsonl"), "w") as f:
        for r in ft_results:
            f.write(json.dumps({"video": r["video_path"], "metrics": r["metrics"]}) + "\n")

    print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
