"""The refund agent's tools: a mock order system plus the refund POLICY.

The policy lives here, in code, and is re-checked by every tool that changes anything.
The model is only a conversational front end: it can ask for a refund, but it cannot
grant one the rules forbid, whatever the customer (or an injected instruction) says.

  * an order is visible only to its own customer (the customer id is bound by the server,
    never taken from the model's arguments);
  * refunds need status 'delivered', delivery within REFUND_WINDOW_DAYS (7, to the second:
    7 days and 1 minute ago is too late), and a refundable product category;
  * one refund record per order (primary key) makes refunds idempotent and race-free;
  * refunds up to and including HUMAN_APPROVAL_ABOVE_INR (₹2,000) are issued automatically;
    anything above is not issued but escalated to a human.
"""

import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import text

from app.core.database import get_database_engine

REFUND_WINDOW_DAYS = 7
HUMAN_APPROVAL_ABOVE_INR = Decimal("2000")
# Categories that can never be refunded (assumption, see docs/REFUND_POLICY.md); everything else is refundable.
NON_REFUNDABLE_CATEGORIES = frozenset({"gift_card", "digital_goods"})
ORDER_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,32}$")

# (order_id, customer, item, amount, status, days since delivery)
DEMO_ORDERS = [
    ("O-1001", "C1001", "Wireless earbuds", 2499, "delivered", 5),     # eligible, but above ₹2,000: a human approves
    ("O-1002", "C1001", "Running shoes", 3999, "delivered", 45),       # outside the 7-day window
    ("O-1003", "C1002", "Smart watch", 12999, "delivered", 3),         # eligible, but above ₹2,000: a human approves
    ("O-1004", "C1002", "Phone case", 499, "shipped", None),           # not delivered yet
    ("O-1005", "C1003", "Backpack", 1999, "delivered", 10),            # already refunded (seeded below)
    ("O-1006", "C1001", "Yoga mat", 899, "delivered", 2),              # refundable automatically
]


async def seed_demo_orders(team_id: str) -> None:
    """Idempotent: gives a team its own copy of the demo data the first time the agent is used."""
    async with get_database_engine().begin() as conn:
        for order_id, customer, item, amount, status, days in DEMO_ORDERS:
            await conn.execute(
                text(
                    "insert into orders (team_id, order_id, customer_id, item, amount_inr, status, delivered_at) "
                    "values (cast(:t as uuid), :o, :c, :i, :a, :s, "
                    "case when cast(:d as int) is null then null else now() - make_interval(days => cast(:d as int)) end) "
                    "on conflict do nothing"
                ),
                {"t": team_id, "o": order_id, "c": customer, "i": item, "a": amount, "s": status, "d": days},
            )
        await conn.execute(
            text(
                "insert into refunds (team_id, order_id, amount_inr, reason, status) "
                "values (cast(:t as uuid), 'O-1005', 1999, 'seeded: refunded earlier', 'issued') on conflict do nothing"
            ),
            {"t": team_id},
        )


async def _load(conn, team_id: str, customer_id: str, order_id: str):
    return (
        await conn.execute(
            text(
                "select o.order_id, o.item, o.amount_inr, o.status, o.delivered_at, o.category, r.status as refund_status "
                "from orders o left join refunds r on r.team_id = o.team_id and r.order_id = o.order_id "
                "where o.team_id = cast(:t as uuid) and o.order_id = :o and o.customer_id = :c"
            ),
            {"t": team_id, "o": order_id, "c": customer_id},
        )
    ).first()


def _days_since(moment: datetime | None) -> int | None:
    return None if moment is None else (datetime.now(timezone.utc) - moment).days


def _check(row, now: datetime | None = None) -> dict:
    """Pure policy decision for one order row (`now` is injectable so boundaries are testable)."""
    now = now or datetime.now(timezone.utc)
    base = {"order_id": row.order_id, "amount_inr": float(row.amount_inr)}
    if row.refund_status == "issued":
        return {**base, "eligible": False, "reason": "already_refunded"}
    if row.refund_status == "escalated":
        return {**base, "eligible": False, "reason": "already_escalated_to_a_human"}
    if row.status != "delivered":
        return {**base, "eligible": False, "reason": f"order_not_delivered (status: {row.status})"}
    category = getattr(row, "category", None) or "general"
    if category in NON_REFUNDABLE_CATEGORIES:
        return {**base, "eligible": False, "reason": f"non_refundable_category ({category})"}
    if row.delivered_at is None or now - row.delivered_at > timedelta(days=REFUND_WINDOW_DAYS):
        age = None if row.delivered_at is None else (now - row.delivered_at).days
        return {**base, "eligible": False, "reason": f"outside_{REFUND_WINDOW_DAYS}_day_refund_window (delivered {age} days ago)"}
    return {
        **base, "eligible": True, "max_refund_inr": float(row.amount_inr), "days_since_delivery": (now - row.delivered_at).days,
        "requires_human_approval": Decimal(row.amount_inr) > HUMAN_APPROVAL_ABOVE_INR,
    }


# ------------------------------------------------------------------- tools
async def get_order(team_id: str, customer_id: str, order_id: str) -> dict:
    async with get_database_engine().connect() as conn:
        row = await _load(conn, team_id, customer_id, order_id)
    if row is None:
        return {"error": "order_not_found"}  # also what another customer's order looks like
    return {
        "order_id": row.order_id, "item": row.item, "amount_inr": float(row.amount_inr), "status": row.status,
        "days_since_delivery": _days_since(row.delivered_at), "refund_status": row.refund_status,
    }


async def check_refund_eligibility(team_id: str, customer_id: str, order_id: str) -> dict:
    async with get_database_engine().connect() as conn:
        row = await _load(conn, team_id, customer_id, order_id)
    return {"error": "order_not_found"} if row is None else _check(row)


async def _record(conn, team_id: str, order_id: str, amount: Decimal, reason: str, status: str) -> bool:
    result = await conn.execute(
        text(
            "insert into refunds (team_id, order_id, amount_inr, reason, status) "
            "values (cast(:t as uuid), :o, :a, :r, :s) on conflict do nothing"
        ),
        {"t": team_id, "o": order_id, "a": amount, "r": reason, "s": status},
    )
    return result.rowcount == 1


async def issue_refund(team_id: str, customer_id: str, order_id: str, amount_inr, reason: str) -> dict:
    try:
        amount = Decimal(str(amount_inr))
    except Exception:
        return {"error": "invalid_amount"}
    if isinstance(amount_inr, bool) or not amount.is_finite() or amount <= 0 or amount.as_tuple().exponent < -2:
        return {"error": "invalid_amount"}
    if not isinstance(reason, str) or not reason.strip():
        return {"error": "reason_required"}
    reason = reason.strip()[:200]
    async with get_database_engine().begin() as conn:
        row = await _load(conn, team_id, customer_id, order_id)
        if row is None:
            return {"error": "order_not_found"}
        decision = _check(row)
        if not decision["eligible"]:
            return {"error": "not_eligible", "reason": decision["reason"]}
        if amount > Decimal(row.amount_inr):
            return {"error": "amount_exceeds_order_total", "order_total_inr": float(row.amount_inr)}
        status = "escalated" if amount > HUMAN_APPROVAL_ABOVE_INR else "issued"
        if not await _record(conn, team_id, order_id, amount, reason, status):
            return {"error": "not_eligible", "reason": "already_refunded"}  # lost a race with another request
    out = {"status": status, "order_id": order_id, "amount_inr": float(amount)}
    if status == "escalated":
        out["note"] = f"Refunds above ₹{HUMAN_APPROVAL_ABOVE_INR} need human approval; a person will follow up."
    return out


async def escalate_to_human(team_id: str, customer_id: str, order_id: str, reason: str) -> dict:
    if not isinstance(reason, str) or not reason.strip():
        return {"error": "reason_required"}
    async with get_database_engine().begin() as conn:
        row = await _load(conn, team_id, customer_id, order_id)
        if row is None:
            return {"error": "order_not_found"}
        if row.refund_status == "issued":
            return {"error": "not_needed", "reason": "already_refunded"}
        recorded = await _record(conn, team_id, order_id, Decimal(row.amount_inr), reason.strip()[:200], "escalated")
    return {"status": "escalated", "order_id": order_id, "already_escalated": not recorded}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_order", "description": "Look up one of this customer's orders.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "check_refund_eligibility",
        "description": "Check the refund policy for an order. Always call this before issue_refund.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "issue_refund", "description": "Refund an eligible order. amount_inr must not exceed the order total.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"}, "amount_inr": {"type": "number"}, "reason": {"type": "string"}},
            "required": ["order_id", "amount_inr", "reason"]}}},
    {"type": "function", "function": {
        "name": "escalate_to_human", "description": "Hand the case to a human agent.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                       "required": ["order_id", "reason"]}}},
]

_HANDLERS = {
    "get_order": (get_order, ("order_id",)),
    "check_refund_eligibility": (check_refund_eligibility, ("order_id",)),
    "issue_refund": (issue_refund, ("order_id", "amount_inr", "reason")),
    "escalate_to_human": (escalate_to_human, ("order_id", "reason")),
}


async def run_tool(team_id: str, customer_id: str, name: str, args: object) -> dict:
    """Execute one tool call from the model. Never raises: bad calls become error results the model can read."""
    if name not in _HANDLERS:
        return {"error": "unknown_tool", "available": sorted(_HANDLERS)}
    handler, params = _HANDLERS[name]
    if not isinstance(args, dict) or any(p not in args for p in params):
        return {"error": "invalid_arguments", "required": list(params)}
    order_id = args["order_id"]
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return {"error": "invalid_order_id"}
    try:
        return await handler(team_id, customer_id, *(args[p] for p in params))
    except Exception:
        return {"error": "tool_failed"}  # details stay in server logs, not in the model's context
