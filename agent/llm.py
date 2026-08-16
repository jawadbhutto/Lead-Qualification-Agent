import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
client = Groq(api_key=GROQ_API_KEY)

def ask_llm(system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model=GROQ_MODEL, temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
    )
    return response.choices[0].message.content
