import argparse
import logging
import shutil
import sys
from pathlib import Path

from src.config import Config
from src.ingest.extractor import extract_file, extract_directory
from src.ingest.vision import VisionDescriber
from src.ingest.chunker import Chunk, chunk_documents
from src.store.chroma import ChromaStore
from src.search.embedder import Embedder
from src.search.hybrid import BM25Index
from src.query.rag import RAGEngine
from src.bot.slack_handler import SlackBot

logger = logging.getLogger(__name__)


def cmd_ingest(args):
    config = Config(require_slack=False)
    target = Path(args.path)

    if not target.exists():
        print(f"경로를 찾을 수 없습니다: {args.path}")
        sys.exit(1)

    images_dir = Path(config.IMAGES_DIR)
    store = ChromaStore(config.CHROMA_PERSIST_DIR)
    bm25 = BM25Index(config.BM25_INDEX_PATH)

    # --reset
    if args.reset:
        print("기존 데이터를 초기화합니다...")
        store.reset()
        if images_dir.exists():
            shutil.rmtree(images_dir)
        bm25_path = Path(config.BM25_INDEX_PATH)
        if bm25_path.exists():
            bm25_path.unlink()

    images_dir.mkdir(parents=True, exist_ok=True)

    # [1/5] 문서 추출
    print(f"[1/5] Loading files from {args.path} ...")
    if target.is_dir():
        documents = extract_directory(target, images_dir, config)
    else:
        documents = extract_file(target, images_dir, config)

    total_images = sum(len(d.images) for d in documents)
    total_tables = sum(len(d.tables) for d in documents)
    print(f"      Extracted {len(documents)} pages, {total_images} images, {total_tables} tables")

    # [2/5] 이미지 설명
    print("[2/5] Generating image descriptions (GPT-4o Vision) ...")
    vision = VisionDescriber(config)
    vision.describe_batch(documents)
    described = sum(1 for d in documents for img in d.images if img.description)
    print(f"      Described {described} images")

    # [3/5] 청킹
    print("[3/5] Chunking ...")
    chunks = chunk_documents(documents, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    text_cnt = sum(1 for c in chunks if c.metadata.get("chunk_type") == "text")
    img_cnt = sum(1 for c in chunks if c.metadata.get("chunk_type") == "image")
    tbl_cnt = sum(1 for c in chunks if c.metadata.get("chunk_type") == "table")
    print(f"      Created {len(chunks):,} chunks (text: {text_cnt:,}, image: {img_cnt:,}, table: {tbl_cnt:,})")

    # [4/5] 임베딩 + 저장
    print("[4/5] Embedding and storing (ChromaDB) ...")
    embedder = Embedder(config)
    stored = embedder.embed_and_store(chunks, store)
    print(f"      Stored {stored:,} vectors")

    # [5/5] BM25 인덱스
    print("[5/5] Building keyword index (BM25) ...")
    bm25.build(chunks)
    bm25.save()
    print(f"      Indexed {len(chunks):,} chunks")

    print(f"Done! Total: {stored:,} vectors | {total_images} images | BM25 ready")


def cmd_serve(args):
    config = Config(require_slack=True)
    store = ChromaStore(config.CHROMA_PERSIST_DIR)

    if store.count() == 0:
        print("먼저 `python main.py ingest`로 문서를 투입하세요.")
        sys.exit(1)

    embedder = Embedder(config)
    bm25 = BM25Index(config.BM25_INDEX_PATH)

    if not bm25.load():
        logger.warning("BM25 인덱스가 없어 재구축합니다...")
        all_docs = store.get_all_documents()
        rebuild_chunks = [
            Chunk(text=d["text"], metadata=d["metadata"])
            for d in all_docs
        ]
        bm25.build(rebuild_chunks)
        bm25.save()
        logger.info("BM25 인덱스 재구축 완료: %d 문서", len(rebuild_chunks))

    rag = RAGEngine(config, store, embedder, bm25)
    bot = SlackBot(config, rag)
    print("Slack 봇을 시작합니다...")
    bot.start()


def main():
    parser = argparse.ArgumentParser(description="doc-rag: 문서 기반 Q&A 시스템")
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest", help="문서 투입")
    ingest_parser.add_argument("path", help="파일 또는 디렉토리 경로")
    ingest_parser.add_argument("--reset", action="store_true", help="기존 데이터 초기화 후 투입")

    serve_parser = subparsers.add_parser("serve", help="Slack 봇 실행")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
