"""Built-in eval dataset: support-ticket triage, 25 items, 5 per label.

Items are interleaved by label, so any prefix (the `limit` option) stays balanced.
Several are Hinglish or Hindi, because that is what this gateway's users actually send.
Labels are single lowercase words so scoring can be exact and cannot be argued with.
"""

from dataclasses import dataclass

LABELS = ["refund", "shipping", "billing", "account", "other"]


@dataclass(frozen=True)
class Item:
    id: str
    input: str
    expected: str


_BY_LABEL = {
    "refund": [
        "I want my money back for the earbuds, they stopped working after two days.",
        "Please refund order O-1002, the shoes are the wrong size.",
        "The product was damaged when it arrived. How do I return it and get a refund?",
        "मुझे अपना पैसा वापस चाहिए, सामान खराब निकला।",
        "I was charged for an item I returned last week. Where is my refund?",
    ],
    "shipping": [
        "My parcel was supposed to arrive on Monday and it still hasn't shown up.",
        "The tracking page says out for delivery since three days. What is going on?",
        "Can you change the delivery address for my order? It has not shipped yet.",
        "Mera order abhi tak nahi aaya, courier kab deliver karega?",
        "The package arrived at the wrong address, can you reship it?",
    ],
    "billing": [
        "I was charged twice for the same subscription this month.",
        "Can you send me a GST invoice for my last purchase?",
        "My card was declined but the money was still deducted from my account.",
        "Mujhe galat amount ka bill mila hai, please check karo.",
        "Why did the price on my invoice change after I placed the order?",
    ],
    "account": [
        "I forgot my password and the reset email never arrives.",
        "How do I change the phone number linked to my profile?",
        "My account got locked after too many login attempts.",
        "मेरा अकाउंट डिलीट करना है, इसका तरीका बताइए।",
        "I cannot log in with Google since yesterday.",
    ],
    "other": [
        "Do you have a store in Pune where I can try the products?",
        "I love the new packaging, just wanted to say thanks to the team!",
        "Are you hiring software engineers right now?",
        "Can I partner with you to sell your products in my college?",
        "What are your customer support hours on public holidays?",
    ],
}


def ticket_triage() -> list[Item]:
    items = []
    for i in range(5):
        for label in LABELS:
            items.append(Item(f"{label}-{i + 1}", _BY_LABEL[label][i], label))
    return items


DATASETS = {"ticket-triage": ticket_triage}
