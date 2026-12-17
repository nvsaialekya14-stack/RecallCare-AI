import csv
import io
import logging
import os
import time
from pathlib import Path
from typing import Any
from flask import current_app
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from extensions import db
from models import DocumentChunk, KnowledgeDocument, utcnow
from .security import sanitize_prompt_injection, sanitize_sensitive_data

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')
logger = logging.getLogger(__name__)

_EMBEDDER_CACHE: dict[str, Any] = {}
_CHROMA_CLIENT_CACHE: dict[str, Any] = {}


def get_embedding_model(model_name: str | None = None):
    if not model_name:
        try:
            model_name = current_app.config.get('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2')
        except RuntimeError:
            model_name = 'all-MiniLM-L6-v2'
    if model_name not in _EMBEDDER_CACHE:
        hf_cache = Path.home() / '.cache' / 'huggingface' / 'hub'
        cached_exists = hf_cache.exists() and any(model_name.replace('/', '--') in p.name for p in hf_cache.iterdir())
        if cached_exists:
            os.environ.setdefault('HF_HUB_OFFLINE', '1')
            os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        from sentence_transformers import SentenceTransformer
        if cached_exists:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name, local_files_only=True)
        else:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


def get_chroma_collection(persist_dir: str | None = None):
    if not persist_dir:
        try:
            persist_dir = current_app.config.get('CHROMA_PERSIST_DIR', 'chroma_db')
        except RuntimeError:
            persist_dir = 'chroma_db'
    os.makedirs(persist_dir, exist_ok=True)
    if persist_dir not in _CHROMA_CLIENT_CACHE:
        import chromadb
        _CHROMA_CLIENT_CACHE[persist_dir] = chromadb.PersistentClient(
            path=persist_dir,
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
    client = _CHROMA_CLIENT_CACHE[persist_dir]
    return client.get_or_create_collection(
        name='recallcare_knowledge_base',
        metadata={'hnsw:space': 'cosine'},
    )


def extract_document_text(file_path: str, file_type: str) -> str:
    """Extract clean text from PDF, DOCX, TXT, or CSV documents."""
    ftype = file_type.lower().lstrip('.')
    if ftype == 'pdf':
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        pages = [page.extract_text() or '' for page in reader.pages]
        return '\n\n'.join(p.strip() for p in pages if p.strip())

    if ftype == 'docx':
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        return '\n'.join(parts)

    if ftype == 'csv':
        with open(file_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
            raw = f.read()
        buf = io.StringIO(raw)
        reader = csv.DictReader(buf)
        if reader.fieldnames:
            lines = []
            for row in reader:
                row_str = '; '.join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
                if row_str:
                    lines.append(row_str)
            return '\n'.join(lines)
        return raw

    # txt or fallback
    with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read()


class HybridRAGService:
    """
    Production RAG pipeline using LangChain TextSplitters + Local Sentence Transformers
    + Persistent ChromaDB vector store with role-based access control and lifecycle sync.
    """

    def __init__(self, persist_dir: str | None = None, embedding_model_name: str | None = None):
        self.persist_dir = persist_dir
        self.embedding_model_name = embedding_model_name
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=120,
            separators=['\n\n', '\n', '. ', '; ', ' ', ''],
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = get_embedding_model(self.embedding_model_name)
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def index_document(self, doc: KnowledgeDocument) -> dict[str, Any]:
        """Extract text, chunk with LangChain, embed with Sentence Transformers, and persist in ChromaDB."""
        try:
            doc.embedding_status = 'Extracting & Chunking...'
            db.session.commit()

            raw_text = extract_document_text(doc.file_path, doc.file_type)
            clean_text = sanitize_sensitive_data(sanitize_prompt_injection(raw_text)).strip()
            if not clean_text:
                doc.status = 'failed'
                doc.embedding_status = 'Failed (Empty Text)'
                doc.error_message = 'No readable text could be extracted from this file.'
                db.session.commit()
                return {'ok': False, 'error': doc.error_message}

            # Remove any outdated vectors & SQLite chunks first (safe re-indexing / update)
            self.remove_document_vectors(doc)

            lc_docs = self.splitter.create_documents(
                texts=[clean_text],
                metadatas=[{
                    'document_id': doc.id,
                    'title': doc.title,
                    'filename': doc.filename,
                    'category': doc.category,
                    'access_level': doc.access_level,
                }],
            )

            if not lc_docs:
                lc_docs = [LCDocument(page_content=clean_text, metadata={
                    'document_id': doc.id,
                    'title': doc.title,
                    'filename': doc.filename,
                    'category': doc.category,
                    'access_level': doc.access_level,
                })]

            doc.embedding_status = 'Generating Embeddings...'
            db.session.commit()

            chunk_texts = [d.page_content for d in lc_docs]
            embeddings = self._embed_texts(chunk_texts)
            collection = get_chroma_collection(self.persist_dir)

            ids = []
            metadatas = []
            new_chunk_rows = []
            for idx, lc_doc in enumerate(lc_docs):
                cid = f"doc_{doc.id}_chunk_{idx}"
                ids.append(cid)
                meta = {
                    'document_id': int(doc.id),
                    'title': str(doc.title),
                    'filename': str(doc.filename),
                    'category': str(doc.category),
                    'access_level': str(doc.access_level),
                    'chunk_index': int(idx),
                }
                metadatas.append(meta)
                new_chunk_rows.append(DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    chroma_id=cid,
                    content=lc_doc.page_content,
                    token_estimate=max(1, len(lc_doc.page_content.split())),
                ))

            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=chunk_texts,
                metadatas=metadatas,
            )

            for row in new_chunk_rows:
                db.session.add(row)

            doc.extracted_text = clean_text
            doc.content_preview = clean_text[:600]
            doc.char_count = len(clean_text)
            doc.chunk_count = len(new_chunk_rows)
            doc.status = 'indexed'
            doc.embedding_status = 'Embeddings Ready'
            doc.error_message = ''
            doc.last_indexed_at = utcnow()
            db.session.commit()

            return {'ok': True, 'chunk_count': len(new_chunk_rows), 'char_count': len(clean_text)}
        except Exception as exc:
            logger.exception("Failed to index document %s", doc.id)
            doc.status = 'failed'
            doc.embedding_status = 'Indexing Failed'
            doc.error_message = str(exc)
            db.session.commit()
            return {'ok': False, 'error': str(exc)}

    def remove_document_vectors(self, doc: KnowledgeDocument) -> None:
        """Delete outdated embeddings from ChromaDB and SQLite chunk rows."""
        try:
            collection = get_chroma_collection(self.persist_dir)
            collection.delete(where={'document_id': int(doc.id)})
        except Exception as exc:
            logger.warning("ChromaDB delete warning for doc %s: %s", doc.id, exc)
        DocumentChunk.query.filter_by(document_id=doc.id).delete()
        db.session.commit()

    def delete_document(self, doc: KnowledgeDocument) -> None:
        self.remove_document_vectors(doc)
        if doc.file_path and os.path.exists(doc.file_path):
            try:
                os.remove(doc.file_path)
            except OSError:
                pass
        db.session.delete(doc)
        db.session.commit()

    def retrieve(
        self,
        query: str,
        user_role: str = 'customer',
        top_k: int = 4,
        min_similarity: float = 0.20,
        category_filter: str | None = None,
    ) -> dict[str, Any]:
        """
        Semantic similarity search in ChromaDB using local SentenceTransformer query embedding.
        Enforces role-based access: customers cannot retrieve 'internal' documents.
        """
        t0 = time.perf_counter()
        collection = get_chroma_collection(self.persist_dir)
        total_vectors = collection.count()
        if total_vectors == 0 or not (query or '').strip():
            return {
                'documents': [],
                'chunks': [],
                'citations': [],
                'top_similarity': 0.0,
                'avg_similarity': 0.0,
                'sufficient_context': False,
                'latency_ms': int((time.perf_counter() - t0) * 1000),
            }

        allowed_access = ['public', 'customer', 'internal'] if user_role in ('admin', 'agent') else ['public', 'customer']

        where_clauses: list[dict[str, Any]] = [{'access_level': {'$in': allowed_access}}]
        if category_filter:
            where_clauses.append({'category': category_filter})

        where_filter = where_clauses[0] if len(where_clauses) == 1 else {'$and': where_clauses}

        query_vec = self._embed_texts([query])[0]
        n_results = min(max(1, top_k), total_vectors)

        try:
            raw = collection.query(
                query_embeddings=[query_vec],
                n_results=n_results,
                where=where_filter,
                include=['documents', 'metadatas', 'distances'],
            )
        except Exception as exc:
            logger.warning("ChromaDB query error: %s", exc)
            return {
                'documents': [],
                'chunks': [],
                'citations': [],
                'top_similarity': 0.0,
                'avg_similarity': 0.0,
                'sufficient_context': False,
                'latency_ms': int((time.perf_counter() - t0) * 1000),
            }

        docs_list = (raw.get('documents') or [[]])[0]
        metas_list = (raw.get('metadatas') or [[]])[0]
        dists_list = (raw.get('distances') or [[]])[0]
        ids_list = (raw.get('ids') or [[]])[0]

        lc_documents: list[LCDocument] = []
        retrieved_chunks: list[dict[str, Any]] = []
        citations_by_doc: dict[int, dict[str, Any]] = {}
        similarities: list[float] = []

        for cid, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            if similarity < min_similarity:
                continue
            similarities.append(similarity)
            safe_text = sanitize_prompt_injection(text)
            doc_id = int(meta.get('document_id', 0))
            chunk_idx = int(meta.get('chunk_index', 0))

            lc_documents.append(LCDocument(
                page_content=safe_text,
                metadata={**meta, 'chroma_id': cid, 'similarity': similarity},
            ))
            retrieved_chunks.append({
                'chroma_id': cid,
                'document_id': doc_id,
                'title': meta.get('title', 'Document'),
                'filename': meta.get('filename', ''),
                'category': meta.get('category', ''),
                'access_level': meta.get('access_level', 'public'),
                'chunk_index': chunk_idx,
                'similarity': similarity,
                'excerpt': safe_text[:280],
                'content': safe_text,
            })

            # Track retrieval count on SQLite DocumentChunk
            chunk_row = DocumentChunk.query.filter_by(chroma_id=cid).first()
            if chunk_row:
                chunk_row.retrieval_count += 1

            if doc_id not in citations_by_doc or similarity > citations_by_doc[doc_id]['similarity']:
                citations_by_doc[doc_id] = {
                    'document_id': doc_id,
                    'title': meta.get('title', 'Document'),
                    'filename': meta.get('filename', ''),
                    'category': meta.get('category', ''),
                    'chunk_index': chunk_idx,
                    'similarity': similarity,
                    'excerpt': safe_text[:220],
                }

        if similarities:
            db.session.commit()

        citations = sorted(citations_by_doc.values(), key=lambda c: c['similarity'], reverse=True)
        top_sim = max(similarities) if similarities else 0.0
        avg_sim = round(sum(similarities) / len(similarities), 4) if similarities else 0.0
        latency_ms = int((time.perf_counter() - t0) * 1000)

        return {
            'documents': lc_documents,
            'chunks': retrieved_chunks,
            'citations': citations,
            'top_similarity': top_sim,
            'avg_similarity': avg_sim,
            'sufficient_context': bool(retrieved_chunks),
            'latency_ms': latency_ms,
        }
