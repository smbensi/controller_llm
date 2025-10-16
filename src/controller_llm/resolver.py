from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

from .config import CommandDefinition, CommandLibrary
from .llm import LLMError, LlamaCppClient

_TOKEN_RE = re.compile(r"[\w']+")


@dataclass(slots=True)
class RankedCommand:
    name: str
    score: float
    rationale: str = ""
    slots: Dict[str, str] = field(default_factory=dict)


class CommandResolver:
    """Resolve free-form requests into ranked robot commands."""

    def __init__(self, library: CommandLibrary, llm_client: LlamaCppClient | None = None):
        self.library = library
        self.llm_client = llm_client

    def rank(self, user_text: str, max_results: int = 3) -> List[RankedCommand]:
        user_text = user_text.strip()
        if not user_text:
            return []

        llm_candidates: List[RankedCommand] = []
        if self.llm_client is not None:
            try:
                llm_candidates = self._llm_rank(user_text, max_results)
            except LLMError:
                llm_candidates = []

        if llm_candidates:
            return llm_candidates[:max_results]

        return self._keyword_rank(user_text, max_results)

    # ------------------------------------------------------------------
    def _llm_rank(self, user_text: str, max_results: int) -> List[RankedCommand]:
        prompt = self._build_prompt(user_text, max_results)
        raw = self.llm_client.generate(prompt, stop=None)
        return self._parse_llm_output(raw, max_results)

    def _build_prompt(self, user_text: str, max_results: int) -> str:
        commands_json = json.dumps(self.library.as_prompt_payload(), indent=2)
        return (
            "You are a robotics command router running on an embedded device.\n"
            "Given a JSON array of known commands, choose the best matches for the user's request.\n"
            "Respond in compact JSON with this schema: {\"ranked_commands\": ["
            "{\"name\": str, \"confidence\": float (0-1), \"reason\": str, \"slots\": {slot_name: value}}]}.\n"
            "Only include commands that exist in the provided list.\n"
            f"Return at most {max_results} items, ordered from highest confidence to lowest.\n"
            "Fill \"slots\" when the user request provides values (e.g. contact names or locations).\n"
            "If uncertain, you may return an empty list.\n\n"
            f"Commands: {commands_json}\n\n"
            f"User request: {user_text}\n"
            "JSON response:"
        )

    def _parse_llm_output(self, raw: str, max_results: int) -> List[RankedCommand]:
        payload = self._coerce_json(raw)
        if not isinstance(payload, dict):
            return []
        ranked = payload.get("ranked_commands", [])
        if not isinstance(ranked, Sequence):
            return []

        valid_names = set(self.library.names())
        results: List[RankedCommand] = []
        seen: set[str] = set()
        for item in ranked:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str):
                continue
            if name not in valid_names:
                continue
            if name in seen:
                continue
            score = float(item.get("confidence", 0.0))
            reason = str(item.get("reason", ""))
            slots = item.get("slots") or {}
            if not isinstance(slots, dict):
                slots = {}
            slots = {str(k): str(v) for k, v in slots.items()}
            results.append(RankedCommand(name=name, score=max(0.0, min(score, 1.0)), rationale=reason, slots=slots))
            seen.add(name)
            if len(results) >= max_results:
                break
        return results

    @staticmethod
    def _coerce_json(raw: str) -> dict | list | None:
        raw = raw.strip()
        if not raw:
            return None
        attempts = [raw]
        if raw.startswith("```"):
            attempts.append(CommandResolver._strip_code_fence(raw))
        for candidate in attempts:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                trimmed = CommandResolver._extract_braces(candidate)
                if trimmed and trimmed != candidate:
                    try:
                        return json.loads(trimmed)
                    except json.JSONDecodeError:
                        continue
        return None

    @staticmethod
    def _strip_code_fence(raw: str) -> str:
        return raw.strip("`").strip()

    @staticmethod
    def _extract_braces(raw: str) -> str | None:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        return raw[start : end + 1]

    # ------------------------------------------------------------------
    def _keyword_rank(self, user_text: str, max_results: int) -> List[RankedCommand]:
        tokens = self._normalize(user_text)
        if not tokens:
            return []

        scores: dict[str, float] = {}
        rationales: dict[str, str] = {}
        for command in self.library.commands:
            match_score, matched_terms = self._score_command(tokens, command)
            if match_score <= 0:
                continue
            scores[command.name] = match_score
            if matched_terms:
                rationales[command.name] = f"Matched terms: {', '.join(sorted(matched_terms))}"

        ranked_names = sorted(scores, key=lambda name: scores[name], reverse=True)[:max_results]
        return [
            RankedCommand(name=name, score=min(1.0, scores[name]), rationale=rationales.get(name, ""))
            for name in ranked_names
        ]

    def _score_command(self, user_tokens: Sequence[str], command: CommandDefinition) -> tuple[float, set[str]]:
        lexicon = set(self._normalize_many(command.spellings + command.examples + [command.name]))
        if not lexicon:
            return 0.0, set()
        matched = lexicon.intersection(user_tokens)
        if not matched:
            return 0.0, set()
        coverage = len(matched) / len(lexicon)
        coverage = min(coverage * 2.0, 1.0)
        bonus = 0.1 if command.n_slots == 0 else 0.0
        final_score = max(0.0, min(coverage + bonus, 1.0))
        return final_score, matched

    @staticmethod
    def _normalize(text: str) -> List[str]:
        return [token.lower() for token in _TOKEN_RE.findall(text)]

    def _normalize_many(self, texts: Iterable[str]) -> List[str]:
        result: list[str] = []
        for text in texts:
            result.extend(self._normalize(text))
        return result
