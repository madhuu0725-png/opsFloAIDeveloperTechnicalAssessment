import os
import json
from datetime import datetime, timezone
from openai import OpenAI


def answer(question: str, chunks: list[dict]) -> dict:
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    if not os.getenv("LLM_API_KEY"):
        return {
            "error": "LLM_API_KEY is missing",
            "complaint": question,
        }

    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL"),
        timeout=30,
    )

    context = "\n".join(f"[{c['source']}] {c['text']}" for c in chunks) if chunks else "No matching manual context."

    system_prompt = (
        "You are an Industrial Maintenance Triage Assistant. Analyze the user's complaint using the provided context when applicable. "
        "Return ONLY a valid JSON object with these exact keys:\n"
        '- "category": string (e.g., "Mechanical", "Electrical", "Safety", "Thermal", or "General")\n'
        '- "priority": string ("Low", "Medium", or "High")\n'
        '- "reason": short one-sentence explanation of the issue\n'
        '- "recommended_action": string with troubleshooting steps from the context if relevant, or general inspection advice\n'
        '- "needs_review": boolean (true if High priority or not directly covered in the manual, false otherwise)\n'
        '- "sources": list of cited filenames from the context (empty list if none)\n'
        "Output raw JSON only without markdown fences."
    )

    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nComplaint: {question}"},
        ],
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "category": "General",
            "priority": "Medium",
            "reason": raw,
            "needs_review": True,
        }

    # Add metadata fields matching the triage output format
    data["complaint"] = question
    data["engine"] = model_name
    data["created_at"] = datetime.now(timezone.utc).isoformat()
    return data
