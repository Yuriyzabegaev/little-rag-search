from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np

from cli.lib.semantic_search import cosine_similarity
from cli.lib.types import Document


class MultimodalSearch:
    def __init__(self, documents: list[Document], model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents: list[Document] = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def embed_image(self, image_path: str):
        image = Image.open(fp=image_path)
        image_embeddings = self.model.encode([image])
        return image_embeddings[0]

    def search_with_image(self, image_path: str):
        image_embedding = self.embed_image(image_path=image_path)
        similarities = [
            cosine_similarity(emb, image_embedding) for emb in self.text_embeddings
        ]
        top_5_indices = np.argsort(similarities)[::-1][:5]
        return [
            {"score": similarities[i], "doc": self.documents[i]} for i in top_5_indices
        ]


def verify_image_embedding(image_path: str):
    search = MultimodalSearch(documents=[])
    embedding = search.embed_image(image_path=image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")
