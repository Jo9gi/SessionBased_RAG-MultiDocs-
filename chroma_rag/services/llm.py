import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))


def generate_response(query, retrieved_docs, chat_history=None, global_metadata=None):

    if not retrieved_docs and not global_metadata:
        return "I could not find relevant information."

    context_parts = []
    for doc in retrieved_docs:
        file_name = doc.metadata.get("file_name", "Unknown Document")
        page = doc.metadata.get("page", "Unknown")
        chapter = doc.metadata.get("chapter", "General Content")
        context_parts.append(f"DOCUMENT: {file_name}\nPAGE: {page}\nCHAPTER: {chapter}\nCONTENT:\n{doc.page_content}")

    context = "\n\n---\n\n".join(context_parts)
    
    history_text = ""
    if chat_history:
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_text += f"{role}: {msg['content']}\n"
            
    metadata_text = ""
    if global_metadata:
        metadata_text += "## SESSION METADATA:\n"
        metadata_text += f"Total Uploaded Documents: {global_metadata.get('document_count', 0)}\n"
        names = ", ".join(global_metadata.get('document_names', []))
        metadata_text += f"Document Names: {names}\n"
        chapters = ", ".join(global_metadata.get('chapters', []))
        metadata_text += f"Extracted Chapters/Headings: {chapters}\n"

    prompt = f"""You are an intelligent, precise document analysis assistant. Your primary task is to answer the user's latest question by synthesizing information strictly from the provided document chunks (CONTEXT) and the global tracking data (SESSION METADATA).

## Instructions:
1. Focus primarily on the user's specific "QUESTION". Use the "Conversation History" (if provided) strictly to resolve any pronouns or context needed to understand the question.
2. Read the provided "CONTEXT" and "SESSION METADATA" thoroughly. Your answer must be based *only* on this information. Do not invent, assume, or hallucinate information.
3. Provide a clear, detailed, and directly helpful answer.
4. If the provided data does not contain enough information to answer the "QUESTION", strictly reply with: "I could not find relevant information."
5. Whenever you extract facts from the "CONTEXT", briefly cite your sources inline (e.g. "According to [Document Name, Page X, Chapter Y]...").

{f"## Conversation History:{chr(10)}{history_text}" if history_text else ""}

{metadata_text}

## CONTEXT:
{context}

## QUESTION:
{query}

## ANSWER:
"""
    response = llm.invoke(prompt)
    return response.content.strip()