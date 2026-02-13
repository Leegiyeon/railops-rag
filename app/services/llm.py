from typing import List

import requests

from app.config import settings


class LlamaCppClient:
    def __init__(self) -> None:
        self.base_url = settings.llama_base_url.rstrip("/")
        self.model = settings.llama_model_name

    def answer(self, ask: str, contexts: List[str]) -> str:
        context_block = "\n\n".join(contexts)
        prompt = (
            "당신은 기술 매뉴얼 질의응답 도우미입니다. "
            "제공된 문맥에서만 근거를 찾아 한국어로 간결하게 답하세요.\n\n"
            f"[질문]\n{ask}\n\n"
            f"[문맥]\n{context_block}\n\n"
            "[답변 형식]\n- 절차형으로 정리\n- 추측 금지"
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a precise Korean technical assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 500,
        }

        resp = requests.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
