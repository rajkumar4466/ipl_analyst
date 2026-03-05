"""
Upload SFT and DPO datasets to HuggingFace Hub.

Reads JSONL files, converts them to HuggingFace Dataset objects,
and pushes them to the specified repositories.
"""

import argparse
import json
import os

from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()


def upload_sft_dataset(jsonl_path: str, repo_name: str) -> None:
    """Read an SFT JSONL file, create a HuggingFace Dataset, and push to Hub."""
    records = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print(f"No records found in {jsonl_path}, skipping upload.")
        return

    dataset = Dataset.from_list(records)
    print(f"SFT dataset: {len(dataset)} examples")
    print(f"Columns: {dataset.column_names}")
    print(f"Pushing to {repo_name}...")

    dataset.push_to_hub(repo_name, private=False)
    print(f"SFT dataset uploaded to https://huggingface.co/datasets/{repo_name}")


def upload_dpo_dataset(jsonl_path: str, repo_name: str) -> None:
    """Read a DPO JSONL file, create a HuggingFace Dataset, and push to Hub."""
    records = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print(f"No records found in {jsonl_path}, skipping upload.")
        return

    dataset = Dataset.from_list(records)
    print(f"DPO dataset: {len(dataset)} examples")
    print(f"Columns: {dataset.column_names}")
    print(f"Pushing to {repo_name}...")

    dataset.push_to_hub(repo_name, private=False)
    print(f"DPO dataset uploaded to https://huggingface.co/datasets/{repo_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Upload SFT and DPO datasets to HuggingFace Hub"
    )
    parser.add_argument(
        "--sft-data",
        type=str,
        default=None,
        help="Path to SFT JSONL file to upload",
    )
    parser.add_argument(
        "--dpo-data",
        type=str,
        default=None,
        help="Path to DPO JSONL file to upload",
    )
    parser.add_argument(
        "--hf-username",
        type=str,
        required=True,
        help="HuggingFace username (e.g., 'your-username')",
    )
    parser.add_argument(
        "--sft-repo-name",
        type=str,
        default="ipl-cricket-analyst-sft",
        help="Repository name for SFT dataset (default: ipl-cricket-analyst-sft)",
    )
    parser.add_argument(
        "--dpo-repo-name",
        type=str,
        default="ipl-cricket-analyst-dpo",
        help="Repository name for DPO dataset (default: ipl-cricket-analyst-dpo)",
    )

    args = parser.parse_args()

    # Login to HuggingFace
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace Hub via HF_TOKEN.")
    else:
        print("HF_TOKEN not found in environment. Attempting cached login...")
        login()

    if args.sft_data:
        sft_repo = f"{args.hf_username}/{args.sft_repo_name}"
        upload_sft_dataset(args.sft_data, sft_repo)

    if args.dpo_data:
        dpo_repo = f"{args.hf_username}/{args.dpo_repo_name}"
        upload_dpo_dataset(args.dpo_data, dpo_repo)

    if not args.sft_data and not args.dpo_data:
        print("No data files specified. Use --sft-data and/or --dpo-data.")


if __name__ == "__main__":
    main()
