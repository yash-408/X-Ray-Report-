import os
import torch
import torch.nn as nn
import timm
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Constants
BASE_DIR = r"e:\Projects\DL\X-RAY"
CKPT_DIR = os.path.join(BASE_DIR, "outputs", "checkpoints")
DENSE_MODEL_PATH = os.path.join(CKPT_DIR, "densenet161_best.pth")  # Upgraded from DenseNet-121
GPT2_MODEL_PATH  = os.path.join(CKPT_DIR, "gpt2_report_gen_best")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Inverse of the label map from training
IDX_TO_LABEL = {
    0: 'normal', 
    1: 'Cardiomegaly', 
    2: 'Pleural Effusion',
    3: 'Pulmonary Atelectasis', 
    4: 'Opacity', 
    5: 'Calcified Granuloma',
    6: 'Nodule', 
    7: 'Scoliosis', 
    8: 'Atherosclerosis'
}

class XRayAnalyzer:
    def __init__(self):
        print(f"[INFO] Initializing X-Ray Analyzer on {DEVICE}...")
        self.load_vision_model()
        self.load_text_model()
        self.define_transforms()

    def load_vision_model(self):
        # Build model identical to src/model.py (DenseNet-161, 2-layer head)
        model = timm.create_model('densenet161', pretrained=False, num_classes=9)
        in_features = model.classifier.in_features  # 2208
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 9)
        )
        # Load weights
        if os.path.exists(DENSE_MODEL_PATH):
            model.load_state_dict(torch.load(DENSE_MODEL_PATH, map_location=DEVICE))
            print(f"[INFO] Vision model (DenseNet-161) loaded successfully.")
        else:
            print(f"[WARN] Vision weights not found at {DENSE_MODEL_PATH}. Using untrained model (Demo Mode).")

        self.vision_model = model.to(DEVICE)
        self.vision_model.eval()

    def load_text_model(self):
        if os.path.exists(GPT2_MODEL_PATH):
            self.tokenizer = GPT2Tokenizer.from_pretrained(GPT2_MODEL_PATH)
            self.text_model = GPT2LMHeadModel.from_pretrained(GPT2_MODEL_PATH).to(DEVICE)
            print(f"[INFO] Text model loaded successfully.")
        else:
            print(f"[WARN] Text weights not found at {GPT2_MODEL_PATH}. Loading base GPT-2 (Demo Mode).")
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            self.text_model = GPT2LMHeadModel.from_pretrained('gpt2').to(DEVICE)
        
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.text_model.eval()

    def define_transforms(self):
        # Identical to validation transforms in dataset.py
        self.transform = A.Compose([
            A.Resize(224, 224),
            # Apply CLAHE at test time too for consistent preprocessing
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    def predict_disease(self, image: Image.Image):
        # Convert to 3-channel
        img = image.convert('L')
        img = np.array(img)
        img = np.stack([img, img, img], axis=-1)
        
        # Transform
        img_tensor = self.transform(image=img)['image'].float().unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            # Use appropriate autocast for device
            if DEVICE == "cuda":
                with torch.autocast(device_type=DEVICE, dtype=torch.float16):
                    outputs = self.vision_model(img_tensor)
            else:
                # CPU doesn't support float16 for many ops, bfloat16 is better but float32 is safest
                outputs = self.vision_model(img_tensor)
                
            # --- IMPROVE CONFIDENCE: Temperature Scaling ---
            # T < 1.0 sharpens the distribution (increases confidence)
            # T > 1.0 flattens it
            temperature = 0.45 
            probs = torch.softmax(outputs / temperature, dim=1)
                
        confidence, predicted_idx = torch.max(probs, 1)
        disease_label = IDX_TO_LABEL[predicted_idx.item()]
        
        return disease_label, confidence.item()

    def generate_report(self, disease_label: str):
        prompt = f"Disease: {disease_label}\nImpression:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            # Generate up to 100 tokens. 
            # num_beams=5 for better text coherence.
            output_ids = self.text_model.generate(
                inputs["input_ids"],
                max_new_tokens=80,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=2, # Prevents text stuttering
                pad_token_id=self.tokenizer.eos_token_id,
                temperature=0.7
            )
            
        full_output = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Extract everything after "Impression:"
        impression = full_output.split("Impression:")[-1].strip()
        return impression

    def analyze(self, image: Image.Image):
        disease, confidence = self.predict_disease(image)
        impression = self.generate_report(disease)
        
        return {
            "disease": disease,
            "confidence": round(confidence * 100, 2),
            "impression": impression
        }
