import os
import pandas as pd
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from torch.utils.data import Dataset

# --- Configuration ---
BASE_DIR = r"e:\Projects\DL\X-RAY"
BAL_DIR = os.path.join(BASE_DIR, "balanced_dataset")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "checkpoints", "gpt2_report_gen_best")

class ReportDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length=128):
        df = pd.read_csv(csv_path)
        # Drop rows where impression or primary_label is missing to be safe
        df = df.dropna(subset=['impression', 'primary_label'])
        
        self.encodings = []
        for _, row in df.iterrows():
            disease = row['primary_label']
            impression = row['impression']
            
            # The exact prompt structure the model will see 
            text = f"Disease: {disease}\nImpression: {impression}<|endoftext|>"
            
            # Tokenize
            enc = tokenizer(text, truncation=True, max_length=max_length, padding="max_length")
            self.encodings.append(enc)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val) for key, val in self.encodings[idx].items()}
        # For Causal Language Modeling (GPT-2), labels are equal to input_ids
        item["labels"] = item["input_ids"].clone()
        return item

def main():
    print("=" * 55)
    print("  PHASE 4 — TRAINING GPT-2 REPORT GENERATOR")
    print("=" * 55)
    
    print("[INFO] Loading Tokenizer and Pre-trained GPT-2...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    # GPT-2 has no padding token by default, we use EOS token
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    # Resize model embeddings if we added tokens (we just defined pad_token)
    model.config.pad_token_id = tokenizer.pad_token_id
    
    print("[INFO] Loading datasets...")
    train_dataset = ReportDataset(os.path.join(BAL_DIR, "train.csv"), tokenizer)
    val_dataset = ReportDataset(os.path.join(BAL_DIR, "val.csv"), tokenizer)
    
    print(f"[INFO] Train Size: {len(train_dataset)}, Val Size: {len(val_dataset)}")
    
    # Training Arguments specifically tuned for 4GB VRAM
    training_args = TrainingArguments(
        output_dir=os.path.join(BASE_DIR, "outputs", "checkpoints", "gpt2_temp"),
        num_train_epochs=10,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",       # Evaluate at the end of every epoch
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,          # Keep only 2 newest checkpoints to save disk space
        load_best_model_at_end=True, # Automatically load best weights
        fp16=True,                   # Mixed Precision -> Essential for RTX 2050
        learning_rate=5e-5,
        weight_decay=0.01,
        report_to="none"             # Disable weights&biases logging
    )
    
    # Hugging Face handles formatting input batches
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False # Predict next token (not masked token)
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator
    )
    
    print("\n[INFO] Starting GPT-2 Fine-tuning...")
    trainer.train()
    
    print(f"\n[INFO] Saving best GPT-2 model to {OUT_DIR}")
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("\n[INFO] Phase 4 Training Complete!")

if __name__ == "__main__":
    main()
