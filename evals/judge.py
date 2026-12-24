"""Independent check that cited evidence supports each claim. Separate from the critic."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from copilot.agents.base import context_message
from copilot.config import Settings
from copilot.llm import LLM
from copilot.prompts import load_prompt
from copilot.state import Report


class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    reason: str


class Claim(BaseModel):
    """One graded claim, saved so a person can label a sample."""

    run: str
    text: str
    evidence: list[str]
    supported: bool
    reason: str


async def judge_report(
    llm: LLM, settings: Settings, run: str, report: Report
) -> tuple[list[Claim], float]:
    """Grade the cause of each hypothesis. Returns the claims and the cost."""
    evidence = {item.id: item.summary for item in report.evidence}
    system = load_prompt(settings, "judge")

    async def one(text: str, ids: Sequence[str]) -> tuple[Claim, float]:
        cited = [f"[{i}] {evidence[i]}" for i in ids if i in evidence]
        if not cited or len(cited) < len(ids):
            missing = Claim(
                run=run, text=text, evidence=cited, supported=False, reason="Cites a missing id"
            )
            return missing, 0.0
        reply = await llm.complete(
            agent="judge",
            system=system,
            messages=[context_message(claim=text, evidence=cited)],
            schema=Judgement,
        )
        verdict = reply.parsed
        if not isinstance(verdict, Judgement):
            verdict = Judgement(supported=False, reason="The judge gave no usable answer")
        claim = Claim(
            run=run,
            text=text,
            evidence=cited,
            supported=verdict.supported,
            reason=verdict.reason,
        )
        return claim, reply.cost

    graded = await asyncio.gather(*(one(h.cause, h.evidence_ids) for h in report.hypotheses))
    return [claim for claim, _ in graded], sum(cost for _, cost in graded)
