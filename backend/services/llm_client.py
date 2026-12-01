import os
import time
from google import genai
from dotenv import load_dotenv

load_dotenv(dotenv_path="backend/.env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"


def call_llm(prompt: str, retries: int = 4) -> str:
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            error_text = str(e)
            error_type = type(e).__name__

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                wait_time, reason = 25, "rate limited"
            elif "503" in error_text or "UNAVAILABLE" in error_text:
                wait_time, reason = 15, "overloaded (503)"
            elif ("Timeout" in error_type or "ConnectError" in error_type
                  or "NetworkError" in error_type or "getaddrinfo" in error_text):
                wait_time, reason = 10 * (attempt + 1), "network problem"
            else:
                raise  # unknown error: show it instead of hiding it

            if attempt < retries - 1:
                print(f"[WARN] Gemini {reason}, waiting {wait_time}s before retry {attempt+1}/{retries}...")
                time.sleep(wait_time)

    print("[ERROR] Gemini: giving up after repeated failures for this call")
    return "Error: could not reach the AI service for this request."


if __name__ == "__main__":
    print(call_llm("Say hello in one short sentence."))