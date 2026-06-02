import torch
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image

class ImageModel:
    def __init__(self, model_path):
        self.model_name = "google/vit-base-patch16-224"
        self.processor = ViTImageProcessor.from_pretrained(self.model_name)

        # ✅ Fix: load with ignore_mismatched_sizes=True
        self.model = ViTForImageClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            ignore_mismatched_sizes=True
        )

        # ✅ Try to load state dict safely
        try:
            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            self.model.load_state_dict(state_dict, strict=False)
            print("Image model weights loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load weights exactly. Details: {e}")

        self.model.eval()

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            labels = ["Real", "Fake"]
            prediction = labels[pred_idx]
            confidence = probs[0][pred_idx].item() * 100
        return prediction, confidence, probs
