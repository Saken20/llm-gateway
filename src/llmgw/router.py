"""Rule router: pick a tier by complexity, then apply data-sensitivity and team policy."""

from __future__ import annotations

from llmgw.config import GatewayConfig, ModelConfig, TeamConfig
from llmgw.protocols import PIIResult, RequestContext, RouteDecision
from llmgw.types import ChatCompletionRequest


class RuleRouter:
    def __init__(self, config: GatewayConfig) -> None:
        self._cfg = config
        self._markers = tuple(m.lower() for m in config.routing.complex_markers)

    def is_complex(self, req: ChatCompletionRequest) -> bool:
        r = self._cfg.routing
        text = "\n".join(m.text() for m in req.messages)
        low = text.lower()
        return (
            len(text) > r.simple_max_chars
            or len(req.messages) > r.simple_max_messages
            or "```" in text
            or any(m in low for m in self._markers)
        )

    def usable(self, m: ModelConfig, team: TeamConfig) -> bool:
        return team.allowed_models is None or m.name in team.allowed_models

    def _tier(self, tier: str | None) -> list[ModelConfig]:
        names = self._cfg.routing.tiers.get(tier or "", [])
        return [m for n in names if (m := self._cfg.model(n)) is not None]

    def route(
        self, req: ChatCompletionRequest, ctx: RequestContext, pii: PIIResult
    ) -> RouteDecision:
        r = self._cfg.routing
        team = ctx.team
        tier: str | None
        if req.model == r.auto_model:
            tier = "large" if self.is_complex(req) else "small"
            reason = "complex" if tier == "large" else "simple"
            chain = self._tier(tier)
        elif req.model in r.tiers:
            tier, reason, chain = req.model, "tier", self._tier(req.model)
        else:
            m = self._cfg.model(req.model)
            if m is None or m.kind != "chat":
                return RouteDecision((), "unknown-model", None, pii.has_pii)
            # the asked model first, the rest of its tier as fallback
            tier, reason = m.tier, "explicit"
            chain = [m, *(x for x in self._tier(m.tier) if x.name != m.name)]

        chain = [m for m in chain if self.usable(m, team)]
        sensitive = pii.has_pii
        mask = False
        if sensitive or not team.allow_external:
            onprem = self._cfg.is_onprem
            local = [m for m in chain if onprem(m)]
            if not local:
                # tier has no on-prem model (e.g. large): any on-prem chat model beats leaking data
                local = [
                    m
                    for m in self._cfg.models
                    if m.kind == "chat" and onprem(m) and self.usable(m, team)
                ]
            external = [m for m in chain if not onprem(m)]
            if (
                sensitive
                and team.allow_external
                and r.pii_external_fallback
                and "sensitive_term" not in pii.kinds
                and external
            ):
                chain, mask = local + external, True
            else:
                chain = local
            reason += "+pii" if sensitive else "+onprem-only"
        return RouteDecision(tuple(chain), reason, tier, sensitive, mask)
