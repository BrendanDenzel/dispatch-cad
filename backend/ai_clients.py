"""Cloudflare for transcription, Gemini for parsing. Acts like the Groq client."""
import base64, os
from types import SimpleNamespace as NS
import httpx

def _post(service, url, key, body):
    r = httpx.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"{service} error {r.status_code}: {r.text[:300]}")
    return r.json()

class CloudAI:
    def __init__(self):
        self.audio = NS(transcriptions=NS(create=self._transcribe))
        self.chat = NS(completions=NS(create=self._chat))

    def _transcribe(self, file, **_):
        url = ("https://api.cloudflare.com/client/v4/accounts/" + os.environ["CF_ACCOUNT_ID"]
               + "/ai/run/@cf/openai/whisper-large-v3-turbo")
        audio = base64.b64encode(file[1].read()).decode()
        d = _post("Cloudflare", url, os.environ["CF_API_TOKEN"], {"audio": audio})["result"]
        return NS(text=d.get("text") or "", segments=d.get("segments") or [],
                  duration=(d.get("transcription_info") or {}).get("duration"))

    def _chat(self, messages, temperature=0.1, **_):
        body = {"model": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                "messages": messages, "temperature": temperature}
        d = _post("Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                  os.environ["GEMINI_API_KEY"], body)["choices"][0]
        return NS(choices=[NS(message=NS(content=d["message"].get("content") or ""),
                              finish_reason=d.get("finish_reason"))])
