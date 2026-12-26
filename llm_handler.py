import os

NO_ANSWER = "The knowledge base does not contain sufficient information."


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return NO_ANSWER  # nothing relevant: do not even call the LLM
    if not os.getenv("LLM_API_KEY"):
        return "[No API key - showing top retrieved text] " + chunks[0]["text"]
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.getenv("LLM_BASE_URL"),
                    timeout=30)
    context = "\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"), temperature=0,
        messages=[
            {"role": "system", "content":
             "Answer using ONLY the context. Cite the file name. If the context does not "
             f"answer the question, reply exactly: {NO_ANSWER}"},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return response.choices[0].message.content.strip()
