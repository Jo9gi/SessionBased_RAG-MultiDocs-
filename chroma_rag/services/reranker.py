from sentence_transformers import SentenceTransformer, CrossEncoder

# # ==============================================================================
# # BAAI CODE (Fixed: Must use CrossEncoder, not SentenceTransformer)
# # ==============================================================================
# reranker = CrossEncoder("BAAI/bge-reranker-base")

# def rerank_chunks(query, chunks, top_k):
#     if not chunks:
#         return []

#     # Score every (query, chunk) pair with the cross-encoder
#     pairs = [[query, doc.page_content] for doc in chunks]
#     scores = reranker.predict(pairs)

#     # Convert tensor/numpy array to list and zip with chunks
#     scores = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
#     scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

#     # Print all scores so you can see the full picture during debugging
#     print(f"\nRERANKER SCORES (top {top_k}) for query: {query}")
#     for score, doc in scored[:top_k]:
#         print(f"  score={score:.4f} | page={doc.metadata.get('page')}")

#     # Return the top chunks regardless of score
#     return [doc for _, doc in scored[:top_k]]



# ==============================================================================
# NEW MS-MARCO CROSSENCODER (Accurate, fast on CPU ~1s)
# ==============================================================================
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
MIN_SCORE = -3.0

def rerank_chunks(query, chunks, top_k):
    if not chunks:
        return []

    # Score every (query, chunk) pair with the cross-encoder
    pairs = [[query, doc.page_content] for doc in chunks]
    scores = reranker.predict(pairs)

    # Sort descending by score
    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

    # Print all scores so you can see the full picture during debugging
    print(f"\nRERANKER SCORES (top {top_k}) for query: {query}")
    for score, doc in scored[:top_k]:
        label = "GOOD" if score > 0 else ("WEAK" if score > MIN_SCORE else "NOISE")
        print(f"  score={score:.5f} [{label}] | page={doc.metadata.get('page')}")

    # Return the top chunks regardless of score
    return [doc for _, doc in scored[:top_k]]
