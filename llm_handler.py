import os
import json
from openai import OpenAI

NO_ANSWER = "The knowledge base does not contain sufficient information."


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return json.dumps({"status": "insufficient_information", "message": NO_ANSWER}, indent=2)

    if not os.getenv("LLM_API_KEY"):
        return json.dumps({
            "status": "missing_api_key",
            "message": "No API key - showing top retrieved text",
            "top_chunk": chunks[0]["text"],
        }, indent=2)

    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL"),
        timeout=30,
    )

    context = "\n".join(f"[{c['source']}] {c['text']}" for c in chunks)

    system_prompt = (
        "You are a technical maintenance assistant. Answer using ONLY the provided context. "
        "Return a valid JSON object with the following keys: "
        '"issue" (string), '
        '"troubleshooting_steps" (list of strings), '
        '"safety_precautions" (list of strings from context, or empty list if none), '
        '"sources" (list of cited file names). '
        f'If the context does not answer the question, return ONLY this JSON: {{"status": "insufficient_information", "message": "{NO_ANSWER}"}}. '
        "Output raw JSON only without markdown code fences."
    )

    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )

    raw_output = response.choices[0].message.content.strip()

    # Clean accidental ```json ... ``` wrappers and format cleanly
    if raw_output.startswith("```"):
        raw_output = raw_output.strip("`").removeprefix("json").strip()

    try:
        parsed = json.loads(raw_output)
        return json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        return raw_output
