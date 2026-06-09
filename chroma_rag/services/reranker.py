from sentence_transformers import SentenceTransformer

reranker = SentenceTransformer("BAAI/bge-reranker-v2-m3")


def rerank_chunks(query, chunks, top_k=6):
    if not chunks:
        return []

    # Encode query and chunks using SentenceTransformer
    query_embedding = reranker.encode([query])
    chunk_texts = [doc.page_content for doc in chunks]
    chunk_embeddings = reranker.encode(chunk_texts)

    # Compute similarity between query and all chunks
    similarities = reranker.similarity(query_embedding, chunk_embeddings)[0]

    # Convert tensor to list and zip with chunks
    scores = similarities.tolist()
    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

    # Print all scores so you can see the full picture during debugging
    print(f"\nRERANKER SCORES (top {top_k}) for query: {query}")
    for score, doc in scored[:top_k]:
        print(doc.page_content)
        print(f"  score={score:.4f} | page={doc.metadata.get('page')}")

    # Return the top chunks regardless of score
    return [doc for _, doc in scored[:top_k]]
