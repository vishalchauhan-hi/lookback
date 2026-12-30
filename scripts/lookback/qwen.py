"""Qwen2.5-7B: writes and edits the free texts, and answers questions as a baseline."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

NAME = "Qwen/Qwen2.5-7B-Instruct"
ANSWER_TOKENS = 14


class Qwen:
    """The model in 4 bits; needs about 6 GB."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(NAME, padding_side="left")
        four_bits = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            NAME, device_map={"": 0}, quantization_config=four_bits
        )

    def reply(
        self, requests: list[str], tokens: int, batch: int, temperature: float | None = None
    ) -> list[str]:
        """One reply per request; without a temperature always the most likely words."""
        sampling = {"temperature": temperature, "top_p": 0.95} if temperature else {}
        replies = []
        for start in range(0, len(requests), batch):
            chats = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
                )
                for text in requests[start : start + batch]
            ]
            inputs = self.tokenizer(chats, return_tensors="pt", padding=True).to(0)
            with torch.no_grad():
                output = self.model.generate(
                    **inputs, max_new_tokens=tokens, do_sample=bool(temperature), **sampling
                )
            new = output[:, inputs["input_ids"].shape[1] :]
            replies += [r.strip() for r in self.tokenizer.batch_decode(new, skip_special_tokens=True)]
        return replies


def answer_request(document: str, question: str) -> str:
    return (
        f"Document:\n{document}\n\nQuestion: {question}\nAnswer with the value only (time as 24-hour HH:MM, "
        "calculated if necessary; yes or no for yes/no questions). If the document does not say, answer: absent."
    )
