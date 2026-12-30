"""An encoder of concept names from the Hugging Face hub, pooled the way it was trained."""

from typing import Dict, List

import torch


class ConceptNameEncoder:
    """Unit vectors of concept names: [CLS] for SapBERT and BGE, the last token for Qwen3 Embedding, else the token mean."""

    def __init__(self, model_name: str, device=None, trust_remote_code: bool = False):
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        name = model_name.lower()
        if "embeddinggemma" in name:
            # its vector is made by layers after the pooling, which only sentence-transformers loads
            from sentence_transformers import SentenceTransformer

            self.pooling = "sentence_transformers"
            self.model = SentenceTransformer(model_name, device=str(self.device))
            self.prompt = "STS" if "STS" in self.model.prompts else None
            return
        from transformers import AutoModel, AutoTokenizer

        self.pooling = "cls" if "sapbert" in name or "/bge-" in name else "last_token" if "qwen3-embedding" in name else "mean"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code).eval().to(self.device)

    def describe(self, dim: int) -> Dict:
        """What made the vectors, to keep with them and with a model that is trained on them."""
        return {"model_name": self.model_name, "pooling": self.pooling, "dim": dim}

    @torch.no_grad()
    def embed(self, names: List[str], batch_size: int = 64) -> torch.Tensor:
        if self.pooling == "sentence_transformers":
            return self.model.encode(
                names, batch_size=batch_size, prompt_name=self.prompt, normalize_embeddings=True, convert_to_tensor=True
            ).float().cpu()
        vectors = []
        for first in range(0, len(names), batch_size):
            batch = self.tokenizer(
                names[first : first + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"]
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            elif self.pooling == "last_token":
                # the last token of the name, wherever the padding is
                last = -1 if self.tokenizer.padding_side == "left" else mask.sum(1) - 1
                pooled = hidden[torch.arange(len(hidden)), last]
            else:
                # padding is left out of the mean, so a vector does not depend on the other names of its batch
                weights = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weights).sum(1) / weights.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled.float(), dim=1).cpu())
        return torch.cat(vectors)
