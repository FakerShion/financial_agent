import faiss
import numpy as np


class FaissClient():
    def __init__(self):
        dimension = 1536
        self.index = faiss.IndexFlatL2(dimension)
        self.vector_store = []


    def retrieve_similar(self, query, embedding_model):
        if len(self.vector_store) == 0:
            return []

        emb = embedding_model.embed_query(query)
        D, I = self.index.search(np.array([emb]).astype("float32"), k=3)

        results = []
        for i in I[0]:
            if i < len(self.vector_store):
                results.append(self.vector_store[i])
        return results