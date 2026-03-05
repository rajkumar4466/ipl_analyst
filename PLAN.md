# IPL Cricket Analyst — SFT + DPO Fine-tuning Project

## Context
Build an IPL cricket analyst chatbot by fine-tuning Mistral 7B using SFT (supervised fine-tuning) and DPO (direct preference optimization). The project demonstrates a full LLM training pipeline: data collection → SFT → DPO → evaluation → CLI chat. All training runs on Google Colab (free T4 GPU) using QLoRA. Data is hosted on HuggingFace. Q&A pairs are generated using OpenAI API.

## Project Structure

```
ipl_analyst/
├── data/
│   ├── raw/                          # Raw IPL CSVs (2018-2025)
│   └── processed/                    # Computed stats
├── notebooks/
│   ├── 01_data_collection.ipynb      # Pull IPL data from Kaggle + Cricsheet
│   ├── 02_compute_stats.ipynb        # Aggregate player/team/venue stats
│   ├── 03_generate_sft_data.ipynb    # Generate Q&A pairs via OpenAI API
│   ├── 04_sft_training.ipynb         # QLoRA SFT on Colab
│   ├── 05_generate_dpo_data.ipynb    # Generate + auto-label preference pairs
│   ├── 06_dpo_training.ipynb         # DPO training on Colab
│   └── 07_evaluation.ipynb           # Compare base vs SFT vs SFT+DPO
├── scripts/
│   ├── compute_stats.py              # Functions to compute player/team/venue stats
│   ├── generate_qa.py                # Prompt templates + OpenAI API calls
│   ├── generate_dpo.py               # Generate preference pairs + auto-labeling
│   ├── upload_to_hf.py               # Push datasets to HuggingFace Hub
│   └── chat.py                       # CLI chat with final model
├── templates/
│   └── prompts.py                    # 10 prompt templates for Q&A generation
├── requirements.txt
└── PLAN.md
```

## Phases

### Phase 1: Data Collection & Stats (Local)
1. Download IPL data from Kaggle (2008-2024) + Cricsheet (2025)
2. Filter to 2018-2025
3. Compute player/team/venue stats

### Phase 2: Generate SFT Data (Local, OpenAI API)
4. 10 prompt templates for Q&A generation
5. Generate ~1500 Q&A pairs via GPT-4o-mini
6. Upload to HuggingFace

### Phase 3: SFT Training (Colab)
7. QLoRA fine-tune Mistral 7B on Q&A pairs (~1-2 hrs on T4)

### Phase 4: Generate DPO Data (Colab)
8. Generate preference pairs from SFT model
9. Auto-label + user labels ambiguous pairs

### Phase 5: DPO Training (Colab)
10. DPO fine-tune on preferences (~1-2 hrs on T4)

### Phase 6: Evaluation & CLI
11. Compare base vs SFT vs DPO
12. CLI chat interface
