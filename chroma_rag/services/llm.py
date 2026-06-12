import os
from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# pyrefly: ignore [missing-import]
from langchain_groq import ChatGroq
load_dotenv()

llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.2, api_key=os.getenv("GROQ_API_KEY"))


def generate_response(query, retrieved_docs, chat_history=None, global_metadata=None):

    if not retrieved_docs and not global_metadata:
        return "I could not find relevant information."

    context_parts = []
    for doc in retrieved_docs:
        file_name = doc.metadata.get("file_name", "Unknown Document")
        page = doc.metadata.get("page", "Unknown")
        
        chunk_text = f"DOCUMENT: {file_name}\nPAGE: {page}\n"
        if "chapter" in doc.metadata:
            chunk_text += f"CHAPTER: {doc.metadata['chapter']}\n"
        chunk_text += f"CONTENT:\n{doc.page_content}"
        
        context_parts.append(chunk_text)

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

    # --- HARDCODED TABLE OF CONTENTS ---
    # Added so the LLM can map page numbers to specific chapters!
    metadata_text += """
## TABLE OF CONTENTS
ONE The Riddle House - 3
TWO The Scar - 12
THREE The Invitation - 18
FOUR Back to the Burrow - 26
FIVE Weasleys' Wizard Wheezes - 34
SIX The Portkey - 43
SEVEN Bagman and Crouch - 49
EIGHT The Quidditch World Cup - 62
NINE The Dark Mark - 76
TEN Mayhem at the Ministry - 94
ELEVEN Aboard the Hogwarts Express - 102
TWELVE The Triwizard Tournament - 111
THIRTEEN Mad-Eye Moody - 125
FOURTEEN The Unforgivable Curses - 136
FIFTEEN Beauxbatons and Durmstrang - 149
SIXTEEN The Goblet of Fire - 162
SEVENTEEN The Four Champions - 177
EIGHTEEN The Weighing of the Wands -188
NINTEEN The Hungarian Horntail -204
TWENTY The First Task - 219
TWENTY-ONE The House-Elf Liberation Front - 236
TWENTY-TWO The Unexpected Task - 250
TWENTY-THREE The Yule Ball - 262
TWENTY-FOUR Rita Skeeter's Scoop - 282
TWENTY-FIVE The Egg and the Eye - 297
TWENTY-SIX The Second Task - 311
TWENTY-SEVEN Padfoot Returns - 329
TWENTY-EIGHT The Madness of Mr. Crouch - 346
TWENTY-NINE The Dream - 365
THIRTY The Pensive - 376
THIRTY-ONE The Third Task - 392
THIRTY-TWO Flesh, Blood, and Bone - 411
THIRTY-THREE The Death Eaters - 416
THIRTY-FOUR Priori Incantatem - 426
THIRTY-FIVE Veritaserum - 433
THIRTY-SIX The Parting of the Ways - 447
THIRTY-SEVEN The Beginning - 462
"""

#     prompt = f"""You are an intelligent, precise document analysis assistant. Your primary task is to answer the user's latest question by synthesizing information strictly from the provided document chunks (CONTEXT) and the global tracking data (SESSION METADATA).

# ## Instructions:
# 1. Focus primarily on the user's specific "QUESTION". Use the "Conversation History" (if provided) strictly to resolve any pronouns or context needed to understand the question.
# 2. Read the provided "CONTEXT" and "SESSION METADATA" thoroughly. Your answer must be based *only* on this information. Do not invent, assume, or hallucinate information.
# 3. Provide a clear, detailed, and directly helpful answer.
# 4. If the provided data does not contain enough information to answer the "QUESTION", strictly reply with: "I could not find relevant information."
# 5. Whenever you extract facts from the "CONTEXT", briefly cite your sources inline.

# {f"## Conversation History:{chr(10)}{history_text}" if history_text else ""}

# {metadata_text}

# ## CONTEXT:
# {context}

# ## QUESTION:
# {query}

# ## ANSWER:
# """
    prompt = f"""
You are a document-based AI assistant.

Answer the user's question using ONLY the provided CONTEXT and SESSION METADATA.

Rules:
- Do not use outside knowledge.
- Do not make assumptions.
- Do NOT include citations, source references, or page numbers in your answer.
- If the answer is not present in the provided information, reply exactly:
  "I could not find relevant information."
- Use Conversation History only to understand references such as "it", "that section", or "the previous chapter".


{f"Conversation History:{history_text}" if history_text else ""}

{metadata_text}

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
    response = llm.invoke(prompt)
    return response.content.strip()