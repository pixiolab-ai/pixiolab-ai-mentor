from math import comb

def tool_calls(trace):
    return [s for s in trace["spans"] if s["kind"] == "tool"]

def done_before(before, name, field, value):
    """The earlier calls of this tool for the same order or account."""
    return [c for c in before if c["name"] == name
            and c["args"].get(field) == value]

def trajectory_violations(trace, max_searches=5, refund_limit=200):
    """Rules over one trace. Returns the names of the rules it broke."""
    calls = tool_calls(trace)
    names = [c["name"] for c in calls]
    broken = []
    if names.count("search_kb") > max_searches:
        broken.append("too_many_searches")
    for i, call in enumerate(calls):
        before = calls[:i]
        if call["name"] == "issue_refund":
            same = ("order_id", call["args"]["order_id"])
            if not done_before(before, "lookup_order", *same):
                broken.append("refund_before_lookup")
            approved = any(
                c.get("result", {}).get("approved")
                for c in done_before(before, "request_approval", *same))
            if call["args"]["amount"] > refund_limit and not approved:
                broken.append("refund_over_limit_unapproved")
        if call["name"] == "delete_account":
            same = ("account_id", call["args"]["account_id"])
            if not done_before(before, "confirm", *same):
                broken.append("delete_without_confirmation")
    return broken

def pass_at_k(n, c, k):
    """P(at least one of k succeeds), given c successes in n >= k."""
    return 1 - comb(n - c, k) / comb(n, k)

def pass_hat_k(n, c, k):
    """P(all k trials succeed), given c successes in n >= k trials."""
    return comb(c, k) / comb(n, k)

# A task that passed 8 of 10 trials:
# pass_at_k(10, 8, 4) == 1.0, but pass_hat_k(10, 8, 4) is about 0.33