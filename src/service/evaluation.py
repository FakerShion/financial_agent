import asyncio
from typing import Dict, List
from src.prompt.prompt import refine_prompt


# =========================
# Decision Logic
# =========================
def evaluate_decision(eval_result: Dict) -> str:
    score = eval_result["overall"]

    if score >= 0.8:
        return "accept"

    elif 0.6 <= score < 0.8:
        return "refine"

    else:
        return "reject"


def fallback_response() -> str:
    return (
        "I'm not fully confident in the available information to answer this accurately. "
        "Could you clarify your question or provide more details?"
    )


# =========================
# Main Handler
# =========================
async def handle_evaluation(eval_result) -> Dict:

    decision = evaluate_decision(eval_result)
    action_taken = "none"

    if decision == "accept":
        # ✅ Good answer
        action_taken = "accept"

    elif decision == "refine":
        # ⚡ Medium quality → improve

        action_taken = "refine"

    elif decision == "reject":
        # ❌ Low quality → regenerate or fallback

        action_taken = "regenerate"

    return {
        "evaluation": eval_result,
        "decision": decision,
        "action": action_taken,

    }

