"""
Generate DPO (Direct Preference Optimization) preference pairs from SFT training data.

For each question in the SFT dataset, generates two responses at different temperatures
using OpenAI API, auto-labels obvious preference pairs using heuristics, and flags
ambiguous cases for human review.

Output format: {"prompt": ..., "chosen": ..., "rejected": ...}
"""

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def load_sft_data(path: str) -> list[dict]:
    """Load the Q&A JSONL file produced by generate_qa.py."""
    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def count_stats_mentions(text: str) -> int:
    """Count numbers, percentages, and statistical figures in text."""
    numbers = re.findall(r"\b\d+\.?\d*%?\b", text)
    return len(numbers)


def is_generic(text: str) -> bool:
    """Check whether a response relies on generic filler phrases without stats."""
    generic_phrases = [
        "good player",
        "great player",
        "talented",
        "valuable",
        "amazing",
        "fantastic",
        "wonderful",
        "incredible",
        "brilliant player",
        "one of the best",
        "very good",
        "really good",
    ]
    text_lower = text.lower()
    has_generic = any(phrase in text_lower for phrase in generic_phrases)
    has_stats = count_stats_mentions(text) >= 2
    return has_generic and not has_stats


def auto_label(response_a: str, response_b: str) -> str:
    """
    Auto-label which response is preferred using heuristics.

    Returns:
        "a"  — response_a is better (chosen)
        "b"  — response_b is better (chosen)
        "ambiguous" — needs human review
    """
    stats_a = count_stats_mentions(response_a)
    stats_b = count_stats_mentions(response_b)
    generic_a = is_generic(response_a)
    generic_b = is_generic(response_b)
    too_short_a = len(response_a.strip()) < 50
    too_short_b = len(response_b.strip()) < 50

    # If one response is too short, prefer the other
    if too_short_a and not too_short_b:
        return "b"
    if too_short_b and not too_short_a:
        return "a"

    # If one response is generic filler and the other is not, prefer the other
    if generic_a and not generic_b:
        return "b"
    if generic_b and not generic_a:
        return "a"

    # If one response has significantly more stats, prefer it
    if stats_a >= stats_b + 3:
        return "a"
    if stats_b >= stats_a + 3:
        return "b"

    return "ambiguous"


def generate_response_pair(
    client: OpenAI, question: str, stats_context: str
) -> tuple[str, str]:
    """
    Generate two responses for a question: one conservative/factual
    and one opinionated/insight-driven.

    Uses OpenAI API with GPT-4o-mini to simulate model responses since
    the actual SFT model runs on Colab.

    Returns:
        (conservative_response, creative_response)
    """
    system_conservative = (
        "You are an IPL cricket analyst. Provide a safe, factual response "
        "backed by statistics. Be precise and data-driven. Reference specific "
        "numbers, averages, strike rates, and records where applicable."
    )
    system_creative = (
        "You are an opinionated IPL cricket analyst. Provide an insight-driven, "
        "bold response with your own analysis and opinions. You can reference "
        "stats but focus more on narratives, comparisons, and predictions. "
        "Be engaging and conversational."
    )

    context_msg = f"Relevant stats context:\n{stats_context}\n\n" if stats_context else ""

    conservative = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_conservative},
            {"role": "user", "content": f"{context_msg}{question}"},
        ],
        max_tokens=512,
    )

    creative = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.9,
        messages=[
            {"role": "system", "content": system_creative},
            {"role": "user", "content": f"{context_msg}{question}"},
        ],
        max_tokens=512,
    )

    return (
        conservative.choices[0].message.content.strip(),
        creative.choices[0].message.content.strip(),
    )


def generate_all_dpo(
    sft_data_path: str,
    output_path: str,
    review_path: str,
    limit: int | None = None,
) -> None:
    """
    Main pipeline: load SFT data, generate response pairs, auto-label,
    and save DPO pairs + ambiguous cases.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    sft_data = load_sft_data(sft_data_path)

    if limit is not None:
        sft_data = sft_data[:limit]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(review_path).parent.mkdir(parents=True, exist_ok=True)

    dpo_count = 0
    review_count = 0

    with open(output_path, "w") as out_f, open(review_path, "w") as rev_f:
        for i, item in enumerate(sft_data):
            question = item.get("instruction", item.get("question", item.get("prompt", "")))
            stats_context = item.get("response", item.get("stats_context", item.get("context", "")))

            if not question:
                continue

            print(f"[{i + 1}/{len(sft_data)}] Generating pair for: {question[:80]}...")

            try:
                conservative, creative = generate_response_pair(
                    client, question, stats_context
                )
            except Exception as e:
                print(f"  Error generating responses: {e}")
                continue

            label = auto_label(conservative, creative)

            record = {
                "prompt": question,
                "response_a": conservative,
                "response_b": creative,
            }

            if label == "a":
                dpo_pair = {
                    "prompt": question,
                    "chosen": conservative,
                    "rejected": creative,
                }
                out_f.write(json.dumps(dpo_pair) + "\n")
                dpo_count += 1
                print(f"  -> Labeled: conservative preferred")
            elif label == "b":
                dpo_pair = {
                    "prompt": question,
                    "chosen": creative,
                    "rejected": conservative,
                }
                out_f.write(json.dumps(dpo_pair) + "\n")
                dpo_count += 1
                print(f"  -> Labeled: creative preferred")
            else:
                record["label"] = "ambiguous"
                rev_f.write(json.dumps(record) + "\n")
                review_count += 1
                print(f"  -> Flagged for review")

    print(f"\nDone! {dpo_count} DPO pairs saved to {output_path}")
    print(f"{review_count} ambiguous pairs saved to {review_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate DPO preference pairs from SFT training data"
    )
    parser.add_argument(
        "--sft-data",
        type=str,
        required=True,
        help="Path to the SFT Q&A JSONL file (from generate_qa.py)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for DPO preference pairs (JSONL)",
    )
    parser.add_argument(
        "--review-output",
        type=str,
        required=True,
        help="Output path for ambiguous pairs needing human review (JSONL)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of SFT examples to process (default: all)",
    )

    args = parser.parse_args()
    generate_all_dpo(args.sft_data, args.output, args.review_output, args.limit)


if __name__ == "__main__":
    main()
