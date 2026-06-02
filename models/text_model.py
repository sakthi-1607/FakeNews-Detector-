import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import requests
from bs4 import BeautifulSoup


class TextModel:
    def __init__(self, model_path):
        print("Initializing TextModel (Explainable AI mode)...")

        # --- Load base BERT model ---
        self.model_name = "bert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Create model with 2 output labels (Real/Fake)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            ignore_mismatched_sizes=True
        )

        # Try loading your saved weights
        try:
            state_dict = torch.load(model_path, map_location=torch.device("cpu"))
            self.model.load_state_dict(state_dict, strict=False)
            print("✅ Text model weights loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load text model weights properly. Details: {e}")

        self.model.eval()
        self.labels = ["Fake", "Real"]

        # --- Optional summarizer for evidence compression ---
        try:
            self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
            print("✅ Summarizer pipeline initialized.")
        except Exception as e:
            self.summarizer = None
            print(f"⚠️ Summarizer not available (will fallback to short text). Details: {e}")

    # -----------------------------------------------------------
    # PREDICT FUNCTION
    # -----------------------------------------------------------
    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            prediction = self.labels[pred_idx]
            confidence = probs[0][pred_idx].item() * 100
        return prediction, confidence, probs

    # -----------------------------------------------------------
    # EXPLAIN FUNCTION
    # -----------------------------------------------------------
    def explain(self, text):
        """
        Fetch factual evidence and summarize it into explainable points.
        """

        print("🧠 Generating explainable evidence for:", text)
        try:
            # Extract a short search query from user text
            query = " ".join(text.split()[:10])
            search_url = f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}"

            response = requests.get(search_url, timeout=10)
            if response.status_code != 200:
                # If the exact page doesn't exist, use a Wikipedia search query
                response = requests.get(f"https://en.wikipedia.org/w/index.php?search={query}")

            evidence_points = []

            if response.status_code == 200:
                soup = BeautifulSoup(response.text, "html.parser")
                paragraphs = [p.get_text() for p in soup.find_all("p")[:3]]

                if len(paragraphs) > 0:
                    combined_text = " ".join(paragraphs)

                    # Summarize the evidence if summarizer available
                    if self.summarizer:
                        summary = self.summarizer(
                            combined_text,
                            max_length=120,
                            min_length=40,
                            do_sample=False
                        )[0]["summary_text"]
                    else:
                        summary = combined_text[:400]

                    # Format summary into bullet points
                    for line in summary.split(". "):
                        if len(line.strip()) > 5:
                            evidence_points.append(f"• {line.strip()}.")

                else:
                    evidence_points.append("• No sufficient details found in Wikipedia.")
            else:
                evidence_points.append("• No reliable online source found.")

            explanation = "Evidence & Key Findings:\n" + "\n".join(evidence_points)

        except Exception as e:
            explanation = f"⚠️ Error while generating explanation: {e}"

        return explanation


# -----------------------------------------------------------
# Dummy class for LIME/SHAP integrations (optional)
# -----------------------------------------------------------
class DummyTextPredictor:
    def __init__(self, model_instance):
        self.model_instance = model_instance

    def predict_proba(self, texts):
        results = []
        for t in texts:
            _, _, probs = self.model_instance.predict(t)
            results.append(probs.numpy())
        return results
