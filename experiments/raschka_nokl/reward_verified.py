"""Conservative live gate for the validated exact-scalar RL population."""
import independent_terminal_oracle as oracle
import reward_recovery


REWARD_VERSION = "anchored-scalar-recovery-1-two-checker"


def outcome(text, answer, finish, *, question="", target_unit=""):
    category, proposed = reward_recovery.outcome(
        text, answer, finish, question=question, target_unit=target_unit)
    if not category.startswith("recovered_"):
        return category, proposed
    reference = {"answer": answer, "reference_trusted": True}
    secondary, reason = oracle.score(question, reference, {"completion": text, "finish": "eos"})
    if secondary is None:
        return "new_claim_unconfirmed_" + reason, None
    if secondary != proposed:
        return "new_claim_disputed", None
    return "verified_" + category, proposed
