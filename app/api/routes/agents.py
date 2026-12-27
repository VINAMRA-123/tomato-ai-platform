"""Refund agent API."""

import re

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, model_validator
from sqlalchemy import text

from app.agent import orders, refund
from app.api.deps import authenticate
from app.core.database import get_database_engine
from app.core.errors import GatewayError
from app.services.auth import AuthContext

router = APIRouter(prefix="/v1/agents/refund")
# The assignment's contract path. Same handler as /v1/agents/refund, so the two cannot drift apart.
contract_router = APIRouter()
CUSTOMER_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class RefundRequest(BaseModel):
    """`ticket` (the approved architecture's name) and `message` mean the same thing; send either."""

    model_config = ConfigDict(extra="forbid")
    customer_id: str
    message: str | None = None
    ticket: str | None = None
    model: str = "auto"

    @model_validator(mode="after")
    def _one_text(self):
        if self.message is not None and self.ticket is not None and self.message != self.ticket:
            raise ValueError("send either 'message' or 'ticket', not two different texts")
        if self.message is None:
            self.message = self.ticket
        if self.message is None:
            raise ValueError("'ticket' (or 'message') is required")
        return self


@router.post("")
@contract_router.post("/agent/refund")
async def run_refund_agent(
    body: RefundRequest, request: Request, auth: AuthContext = Depends(authenticate), authorization: str = Header()
):
    if not CUSTOMER_RE.match(body.customer_id):
        raise GatewayError(400, "invalid_customer_id", "customer_id must be 1-32 chars of letters, digits, '_' or '-'.")
    if not body.message.strip() or len(body.message) > refund.MAX_MESSAGE_CHARS:
        raise GatewayError(400, "invalid_message", f"message must be 1-{refund.MAX_MESSAGE_CHARS} characters.")
    return await refund.run(request.app, authorization, auth.team_id, body.customer_id, body.message, body.model)


@router.get("/orders")
async def list_orders(auth: AuthContext = Depends(authenticate)):
    """This team's demo orders and any refunds recorded against them (also seeds them on first use)."""
    await orders.seed_demo_orders(auth.team_id)
    async with get_database_engine().connect() as conn:
        rows = await conn.execute(
            text(
                "select o.order_id, o.customer_id, o.item, o.amount_inr, o.status, r.status as refund_status, r.amount_inr as refund_inr "
                "from orders o left join refunds r on r.team_id = o.team_id and r.order_id = o.order_id "
                "where o.team_id = cast(:t as uuid) order by o.order_id"
            ),
            {"t": auth.team_id},
        )
        return {
            "orders": [
                {"order_id": r.order_id, "customer_id": r.customer_id, "item": r.item, "amount_inr": float(r.amount_inr),
                 "status": r.status, "refund_status": r.refund_status, "refund_inr": float(r.refund_inr) if r.refund_inr is not None else None}
                for r in rows
            ]
        }
