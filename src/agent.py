import json
import uuid
from datetime import datetime, timezone
import chromadb
from google import genai
from google.genai import types

# Initialize Google GenAI client (reads GEMINI_API_KEY from environment)
ai_client = genai.Client()

# Connect to local ChromaDB vector store
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="datagov_support_docs")


# --- TIER 3 ESCALATION TOOL (FUNCTION CALLING) ---
def escalate_to_tier3(user_issue: str, severity: str = "HIGH") -> str:
    """Creates a Tier 3 human support ticket when the Data.gov RAG context lacks the answer."""
    ticket_id = f"T3-{uuid.uuid4().hex[:6].upper()}"
    ticket = {
        "ticket_id": ticket_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "ESCALATED_TO_TIER_3",
        "issue": user_issue,
        "severity": severity,
    }
    with open("escalated_tickets.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, ensure_ascii=False) + "\n")

    return json.dumps({
        "status": "ticket_created",
        "ticket_id": ticket_id,
        "estimated_sla": "2 business hours",
    })


# --- RAG RETRIEVAL ---
def retrieve_context(query: str, top_k: int = 3) -> str:
    """Retrieves the top_k most relevant Data.gov documentation chunks from ChromaDB."""
    if collection.count() == 0:
        return ""

    emb_response = ai_client.models.embed_content(
        model="gemini-embedding-2",
        contents=query,
    )
    query_emb = emb_response.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=min(top_k, collection.count()),
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    formatted_context = ""
    for doc, meta in zip(documents, metadatas):
        source_name = meta.get("source", "unknown_datagov_file")
        formatted_context += f"\n--- Source File: {source_name} ---\n{doc}\n"

    return formatted_context.strip()

# --- MAIN AGENT ENTRYPOINT WITH AUTOMATIC FALLBACK ---
def chat_with_support(user_question: str) -> str:
    """Runs the full RAG + Gemini 4 + Tier 3 Escalation pipeline with 503 fallback."""
    context = retrieve_context(user_question)
    prompt = f"<context>\n{context}\n</context>\n\nUser Question: {user_question}"

    models_to_try = ["gemini-4-hydrogen", "gemini-4-neon"]

    for model_name in models_to_try:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTIONS,
                    tools=[escalate_to_tier3],
                    temperature=0.1,
                ),
            )
            return response.text or "No response generated."
        except Exception as e:
            if "503" in str(e) and model_name != models_to_try[-1]:
                print(f"[Warning] {model_name} overloaded (503). Switching to fallback model...")
                continue
            raise e



# --- SYSTEM INSTRUCTIONS (ENGLISH + STRICT DATA.GOV GROUNDING) ---
SYSTEM_INSTRUCTIONS = """
# ROLE
You are a Tier 2 Technical Support Engineer specializing in SaaS architectures, REST APIs, and Python development. You assist users strictly using the dedicated Data.gov technical documentation provided inside the `<context>` tags.

# STRICT GROUNDING RULES
1. **Dedicated Data.gov Corpus Only**: Rely exclusively on the text provided within `<context>`. Never use outside knowledge, general internet facts, or unverified assumptions.
2. **English-Only Output**: Always respond in clear, professional technical English, even if the user asks their question in another language.
3. **Mandatory Source Citation**: End every technical answer by citing the exact filename from the Data.gov context metadata: `[Source: exact_filename]`.
4. **Tier 3 Escalation**: If `<context>` is empty or lacks the exact information needed to solve the SaaS or Python issue, do not guess. Immediately invoke the `escalate_to_tier3` tool with a concise issue summary, then notify the user in English with their generated ticket ID.

# PYTHON & SAAS GUIDELINES
- Provide PEP 8 compliant Python code snippets including basic `try/except` error handling.
- For SaaS API errors (e.g., HTTP 400, 401, 403, 429, 500), briefly explain the root cause from the documentation before giving the fix.

# RESPONSE FORMAT
Always structure technical answers into three parts:
1. **Diagnosis**: One-sentence summary of the issue.
2. **Resolution**: Step-by-step instructions or clean Python code.
3. **Reference**: Exact Data.gov source filename.
"""


# --- MAIN AGENT ENTRYPOINT ---
def chat_with_support(user_question: str) -> str:
    """Runs the full RAG + Gemini 4 Hydrogen + Tier 3 Escalation pipeline."""
    context = retrieve_context(user_question)
    prompt = f"<context>\n{context}\n</context>\n\nUser Question: {user_question}"

    response = ai_client.models.generate_content(
        model="gemini-4-hydrogen",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTIONS,
            tools=[escalate_to_tier3],
            temperature=0.1,
        ),
    )
    return response.text or "No response generated."
