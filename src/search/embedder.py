import logging

from openai import OpenAI

logger = logging.getLogger(__name__)

BATCH_SIZE = 100


class Embedder:
    def __init__(self, config):
        self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        self._model = config.EMBEDDING_MODEL

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        return all_embeddings

    def embed_and_store(self, chunks, store) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embed_texts(texts)

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            chunk_type = chunk.metadata.get("chunk_type", "text")
            chunk_index = chunk.metadata.get("chunk_index", i)
            chunk_id = f"{source}_{chunk_type}_{chunk_index}"
            ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append(chunk.metadata)

        store.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

        logger.info("임베딩 저장: %d 청크", len(ids))
        return len(ids)

    def embed_query(self, query: str) -> list[float]:
        response = self._client.embeddings.create(
            model=self._model,
            input=[query],
        )
        return response.data[0].embedding
