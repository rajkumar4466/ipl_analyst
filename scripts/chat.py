"""
CLI chat interface for the DPO fine-tuned IPL Cricket Analyst model.

Loads the base Mistral 7B model with a LoRA adapter from HuggingFace,
then runs an interactive input loop for Q&A.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(
    base_model: str, adapter_name: str
) -> tuple[PeftModel, AutoTokenizer]:
    """
    Load Mistral 7B base model with a LoRA adapter using 4-bit quantization.

    Args:
        base_model: HuggingFace model ID for the base model.
        adapter_name: HuggingFace repo name for the LoRA adapter.

    Returns:
        (model, tokenizer) tuple ready for inference.
    """
    print(f"Loading tokenizer from {base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    print(f"Loading adapter from {adapter_name}...")
    model = PeftModel.from_pretrained(model, adapter_name)
    model.eval()

    print("Model loaded successfully.\n")
    return model, tokenizer


def generate_response(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    question: str,
    max_tokens: int = 256,
) -> str:
    """
    Generate a response using the Mistral chat template.

    Args:
        model: The loaded model with adapter.
        tokenizer: The tokenizer.
        question: User's question.
        max_tokens: Maximum number of new tokens to generate.

    Returns:
        The model's response as a string.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert IPL cricket analyst. Provide detailed, "
                "stats-backed analysis of IPL cricket questions. Be specific "
                "with numbers, comparisons, and insights."
            ),
        },
        {"role": "user", "content": question},
    ]

    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only the newly generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    return response


def main():
    parser = argparse.ArgumentParser(
        description="CLI chat interface for the IPL Cricket Analyst model"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.3",
        help="Base model HuggingFace ID (default: mistralai/Mistral-7B-Instruct-v0.3)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        required=True,
        help="HuggingFace repo name for the LoRA adapter",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per response (default: 256)",
    )

    args = parser.parse_args()

    model, tokenizer = load_model(args.base_model, args.adapter)

    print("IPL Cricket Analyst (type 'quit' to exit)")
    print("-" * 50)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        response = generate_response(model, tokenizer, question, args.max_tokens)
        print(f"\nAnalyst: {response}")


if __name__ == "__main__":
    main()
