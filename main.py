#!/usr/bin/env python3
"""
main.py — Document Auditor (local Mistral version)
Performs text extraction, chunked analysis, and writes structured results to JSON.
"""

import argparse
from extract import extract_text
from analyze import analyze_document
from chunker import chunk_text
from utils import save_json, logger

def main():
    p = argparse.ArgumentParser(description="Local Document Auditor using Ollama + Mistral")
    p.add_argument("path", help="Path to file (pdf/docx/txt/csv...)")
    p.add_argument("--model", default="mistral:instruct", help="Ollama model tag")
    p.add_argument("--out", default="report.json", help="Output JSON path")
    p.add_argument("--chunk-size", type=int, default=24000, help="Chunk size (chars)")
    p.add_argument("--overlap", type=int, default=2000, help="Chunk overlap (chars)")
    args = p.parse_args()

    logger.info(f"Reading: {args.path}")
    text, meta = extract_text(args.path)

    if not text or text.strip() == "":
        logger.error("No text extracted. Aborting.")
        raise SystemExit(1)

    # Split text into chunks
    chunks = chunk_text(text, size=args.chunk_size, overlap=args.overlap)
    logger.info(f"Split into {len(chunks)} chunk(s)")

    all_results = []
    for i, chunk in enumerate(chunks, 1):
        logger.info(f"Analyzing chunk {i}/{len(chunks)} ({len(chunk)} chars)")
        result = analyze_document(chunk, model=args.model, source_meta=meta)
        all_results.append(result["analysis"])

    # Merge results into a unified report
    combined = {
        "source_meta": meta,
        "chunks_analyzed": len(chunks),
        "analyses": all_results
    }

    save_json(combined, args.out)
    logger.info(f"✅ Done. Wrote: {args.out}")


if __name__ == "__main__":
    main()
