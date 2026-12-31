def check_trajectory(events, max_searches=5):
    """Rules for an agent that answers from the docs. events: dicts in order,
    e.g. {"kind": "tool", "name": "issue_refund", "approved": True} or
    {"kind": "answer"}. Returns the rules that were broken."""
    problems, searches = [], 0
    for e in events:
        if e["kind"] == "tool" and e["name"] == "search_docs":
            searches += 1
        is_refund = e["kind"] == "tool" and e["name"] == "issue_refund"
        if is_refund and not e.get("approved"):
            problems.append("refund issued without approval")
        if e["kind"] == "answer" and searches == 0:
            problems.append("answered before retrieving")
    if searches > max_searches:
        problems.append(f"{searches} searches (limit {max_searches})")
    return problems
