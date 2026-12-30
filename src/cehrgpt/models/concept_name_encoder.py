"""An encoder of concept names from the Hugging Face hub, pooled the way it was trained."""

from typing import Dict, List

import torch
from sentence_transformers import SentenceTransformer, models, util

# How to pool an encoder that does not ship a sentence-transformers pipeline; the others are pooled by their own.
POOLING_WITHOUT_PIPELINE = {"sapbert": "cls"}
# The prompt of an encoder for comparing two texts of the same kind, where it has one
SIMILARITY_PROMPTS = ("STS", "s2s_query")


class ConceptNameEncoder:
    """Unit vectors of concept names, made by the sentence-transformers pipeline of the encoder."""

    def __init__(self, model_name: str, device=None, trust_remote_code: bool = False):
        self.model_name = model_name
        if util.is_sentence_transformer_model(model_name):
            self.model = SentenceTransformer(model_name, device=device, trust_remote_code=trust_remote_code)
        else:
            pooling = next((p for key, p in POOLING_WITHOUT_PIPELINE.items() if key in model_name.lower()), "mean")
            transformer = models.Transformer(model_name)
            self.model = SentenceTransformer(
                modules=[transformer, models.Pooling(transformer.get_word_embedding_dimension(), pooling)],
                device=device,
            )
        self.prompt = next((name for name in SIMILARITY_PROMPTS if name in self.model.prompts), None)

    def describe(self) -> Dict:
        """What made the vectors, to keep with them and with a model that is trained on them."""
        return {
            "model_name": self.model_name,
            # the steps of the pipeline with their settings, the pooling among them
            "modules": [repr(module) for module in self.model],
            "prompt": self.model.prompts.get(self.prompt),
            "dim": self.model.get_sentence_embedding_dimension(),
        }

    def embed(self, names: List[str], batch_size: int = 64) -> torch.Tensor:
        return (
            self.model.encode(
                names,
                batch_size=batch_size,
                prompt_name=self.prompt,
                normalize_embeddings=True,
                convert_to_tensor=True,
            )
            .float()
            .cpu()
        )
