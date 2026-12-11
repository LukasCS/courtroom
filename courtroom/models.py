"""Chat models the courtroom can use.

- "ollama:<model>"  a free open model served by Ollama on your own computer (CPU is fine).
- "scripted"        no AI at all: fixed sentences built from the case facts. Used by the
                    tests and the static demo so they run anywhere. Its text is labelled.
"""

import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DEFAULT_MODEL = "ollama:qwen2.5:1.5b"


def get_model(spec: str, temperature: float = 0.7, max_tokens: int = 220) -> BaseChatModel:
    if spec == "scripted":
        return ScriptedCourtModel()
    if spec.startswith("ollama:"):
        from langchain_ollama import ChatOllama

        return ChatOllama(model=spec.split(":", 1)[1], temperature=temperature, num_predict=max_tokens)
    raise ValueError(f"unknown model {spec!r}: use 'ollama:<name>' or 'scripted'")


def _field(text: str, name: str) -> str:
    m = re.search(rf"^{name}: (.*)$", text, re.M)
    return m.group(1).strip() if m else ""


class ScriptedCourtModel(BaseChatModel):
    """Deterministic stand-in for a language model. Not AI: it fills fixed sentence
    patterns with the case facts, so tests and the demo page have something to show."""

    @property
    def _llm_type(self) -> str:
        return "scripted-court"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        text = "\n".join(str(m.content) for m in messages)
        role, phase = _field(text, "ROLE"), _field(text, "PHASE")
        facts = re.findall(r"^FACT \d+: (.*)$", text, re.M)
        accused = _field(text, "ACCUSED")
        charge = _field(text, "CHARGE").lower()
        last_other = _field(text, "LAST FROM THE OTHER SIDE")
        n = len(facts) or 1
        pick = lambda i: facts[i % n] if facts else "the record"  # noqa: E731
        cited = next((f for f in facts if f in last_other), "")
        if role == "prosecutor":
            body = {
                "opening": f"Members of the jury, the law on {charge} has no exception for good intentions. "
                           f"Consider this: {pick(3)} That is the act we charge.",
                "rebuttal": (f"The defense points to this: {cited} " if cited else "The defense asks for sympathy. ")
                            + f"But the record is plain. {pick(4)} Sympathy does not change what was done.",
                "closing": f"Every fact you heard confirms the charge. {pick(3)} I ask you to find {accused} guilty.",
            }
        elif role == "defender":
            body = {
                "opening": f"Members of the jury, look at what {accused} faced. {pick(1)} {pick(2)} "
                           "Ask yourselves what a reasonable person would have done.",
                "rebuttal": (f"The prosecution points to this: {cited} " if cited else "The prosecution reads only the rule. ")
                            + f"Yet they skip this: {pick(5)} Outcomes matter, not only rules.",
                "closing": f"No one was left worse off than they would have been. {pick(5)} "
                           f"I ask you to find {accused} not guilty.",
            }
        elif role == "judge" and phase == "instructions":
            body = {"instructions": "Members of the jury, the prosecution argued that the act itself breaks the law, "
                                    "whatever the reason. The defense argued that the circumstances left no fair "
                                    "choice. Weigh only the facts in the record, then give your verdict."}
        elif role == "judge" and phase == "verdict":
            verdict = _field(text, "VERDICT")
            body = {"verdict": f"The jury has found {accused} {verdict.lower()}. "
                               "The court thanks the jury. This trial is closed."}
        else:
            body = {phase: "The court has nothing to add."}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=body.get(phase, "")))])
