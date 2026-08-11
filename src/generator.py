"""The small language model, prompted so that every claim carries a citation.

Two backends:
  HFGenerator        a real transformers causal LM (Qwen2.5, Phi-3, ...)
  ExtractiveGenerator  a dependency-free fallback that stitches together the
                     top retrieved passages with correct citation markers

The fallback exists so the whole pipeline (retrieval, confidence, gate,
metrics) is testable on a laptop with no model weights. It is NOT a baseline
you report; swap in HFGenerator as soon as you have a GPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .config import Config
from .retrieval import RetrievalResult

SYSTEM_PROMPT = """You are a maintenance assistant for a utility company. \
You answer only from the numbered records provided. Every sentence you write \
must end with a citation marker naming the record it came from, for example \
[WO-4471]. If the records do not contain the answer, reply with exactly: \
{refusal}
Be concise and specific. Give quantities and procedure steps when the records \
contain them. Never invent an asset tag, a date or a measurement."""

USER_PROMPT = """Records:
{context}

Question: {question}

Answer, citing a record after every sentence:"""

CITATION = re.compile(r"\[([A-Za-z0-9_.#/-]+)\]")


@dataclass
class Generation:
    text: str
    samples: list[str] = field(default_factory=list)   # for semantic dispersion
    logprob_mean: float | None = None                  # mean token logprob, if available
    self_eval_prob: float | None = None                # P(True), filled by confidence.py

    def cited_ids(self) -> list[str]:
        return CITATION.findall(self.text)

    def sentences(self) -> list[str]:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", self.text) if s.strip()]

    def uncited_sentences(self) -> list[str]:
        return [s for s in self.sentences() if not CITATION.search(s)]


class Generator(Protocol):
    def generate(self, question: str, retrieval: RetrievalResult, n_samples: int = 0) -> Generation:
        ...


def build_prompt(cfg: Config, question: str, retrieval: RetrievalResult) -> tuple[str, str]:
    refusal = cfg.get_path("generator.refusal_string", "I am not confident enough to answer.")
    return (
        SYSTEM_PROMPT.format(refusal=refusal),
        USER_PROMPT.format(context=retrieval.as_context(), question=question),
    )


class HFGenerator:
    """transformers backend. Imports are lazy so `import src.generator` is cheap."""

    def __init__(self, cfg: Config):
        import torch  # noqa: F401  (imported for side effect of device selection below)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.torch = torch
        name = cfg.get_path("generator.model")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.model.eval()
        self.max_new_tokens = int(cfg.get_path("generator.max_new_tokens", 256))

    def _chat(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _run(self, prompt: str, temperature: float) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

    def generate(self, question: str, retrieval: RetrievalResult, n_samples: int = 0) -> Generation:
        system, user = build_prompt(self.cfg, question, retrieval)
        prompt = self._chat(system, user)
        greedy = self._run(prompt, temperature=0.0)

        samples: list[str] = []
        if n_samples > 0:
            temp = float(self.cfg.get_path("confidence.dispersion_temperature", 0.7))
            samples = [self._run(prompt, temperature=temp) for _ in range(n_samples)]

        return Generation(text=greedy, samples=samples)


class ExtractiveGenerator:
    """Dependency-free stand-in: quote the best-matching sentence from each of
    the top passages, cited correctly. Deterministic, and its 'samples' vary by
    dropping one passage at a time, which gives the dispersion signal something
    real to measure while you are still building the pipeline."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.refusal = cfg.get_path("generator.refusal_string", "I am not confident enough to answer.")

    @staticmethod
    def _overlap(question: str, sentence: str) -> float:
        q = set(re.findall(r"[a-z]{3,}", question.lower()))
        s = set(re.findall(r"[a-z]{3,}", sentence.lower()))
        return len(q & s) / max(1, len(q))

    def _answer_from(self, question: str, passages) -> str:
        if not passages:
            return self.refusal
        parts: list[str] = []
        for p in passages[:3]:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p.text) if s.strip()]
            if not sentences:
                continue
            best = max(sentences, key=lambda s: self._overlap(question, s))
            best = best.rstrip(".") + f" [{p.doc_id}]."
            parts.append(best)
        return " ".join(parts) if parts else self.refusal

    def generate(self, question: str, retrieval: RetrievalResult, n_samples: int = 0) -> Generation:
        text = self._answer_from(question, retrieval.passages)
        samples: list[str] = []
        for i in range(n_samples):
            held_out = retrieval.passages[:i] + retrieval.passages[i + 1:]
            samples.append(self._answer_from(question, held_out))
        return Generation(text=text, samples=samples)


def build_generator(cfg: Config, force_fallback: bool = False) -> Generator:
    """Try the real model, fall back to the extractive stand-in with a warning."""
    if force_fallback:
        print("[generator] using ExtractiveGenerator (forced)")
        return ExtractiveGenerator(cfg)
    try:
        return HFGenerator(cfg)
    except Exception as exc:
        print(
            f"[generator] could not load {cfg.get_path('generator.model')} "
            f"({type(exc).__name__}: {exc}); falling back to ExtractiveGenerator. "
            "Results from the fallback are for plumbing only, not for the paper."
        )
        return ExtractiveGenerator(cfg)
