from dataclasses import dataclass
from typing import Any, Dict, Optional

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, RETRIEVAL_K
from app.services.embedding_service import get_embedding_model


@dataclass
class IndexedVideo:
    video_id: str
    retriever: Any
    transcript_text: str
    chunk_count: int
    source: str = "youtube"


class VectorStoreManager:
    """In-memory per-video FAISS index store."""

    def __init__(self) -> None:
        self._store: Dict[str, IndexedVideo] = {}

    def has_video(self, video_id: str) -> bool:
        return video_id in self._store

    def get_video(self, video_id: str) -> Optional[IndexedVideo]:
        return self._store.get(video_id)

    def index_video(
        self,
        video_id: str,
        transcript_text: str,
        source: str = "youtube",
    ) -> IndexedVideo:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.create_documents([transcript_text])
        embeddings = get_embedding_model()
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVAL_K},
        )
        entry = IndexedVideo(
            video_id=video_id,
            retriever=retriever,
            transcript_text=transcript_text,
            chunk_count=len(chunks),
            source=source,
        )
        self._store[video_id] = entry
        return entry

    def clear(self) -> None:
        self._store.clear()
