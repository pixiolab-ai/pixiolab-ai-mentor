"""What Guide 05 promises about its programs, one test for each promise.

No test calls a model or needs a key. If a package isn't installed, the
tests of its project are skipped.
"""
import subprocess

import pytest

import p01_search_test as p01
import p03_cache_key as p03
import p04_rank_fusion as p04
import p05_circuit_breaker as p05
import p06_tool_rules as p06
import p10_doc_changes as p10
import p14_graph_query as p14
import p16_spans as p16


# ---------- Project 1 ----------

def test_recall_counts_the_gold_spans_that_were_found():
    gold = [{"doc_id": "a", "start": 0, "end": 50},
            {"doc_id": "b", "start": 0, "end": 50}]
    ranked = [{"doc_id": "a", "start": 40, "end": 90},
              {"doc_id": "b", "start": 50, "end": 90}]  # only touches it
    assert p01.recall_at_k(ranked, gold) == 0.5
    assert p01.recall_at_k(ranked, gold, k=0) == 0


def test_a_range_that_includes_zero_proves_nothing():
    same = [0.0, 1.0] * 40
    mean, low, high = p01.paired_bootstrap(same, same[::-1], n_boot=500)
    assert low <= 0 <= high
    mean, low, high = p01.paired_bootstrap([0.5] * 80, [0.7] * 80, n_boot=500)
    assert mean == pytest.approx(0.2) and low > 0


# ---------- Project 2 ----------

def results(broken=(), n=200):
    return {str(i): i not in broken for i in range(n)}


def test_the_gate_stops_a_real_regression_and_lets_noise_through():
    gate = pytest.importorskip("p02_prompt_gate").gate
    assert gate(results(), results(), set())[0] == "pass"
    assert gate(results(), results(range(2)), set())[0] == "warn"
    assert gate(results(), results(range(5)), set())[0] == "fail"


def test_a_critical_case_or_a_missing_result_counts():
    gate = pytest.importorskip("p02_prompt_gate").gate
    assert gate(results(), results([7]), {"7"})[0] == "fail"
    missing = {k: v for k, v in results().items() if int(k) >= 9}
    verdict, report = gate(results(), missing, set())
    assert verdict == "fail" and len(report["broke"]) == 9


# ---------- Project 3 ----------

def test_the_cache_key_ignores_spelling_but_never_the_tenant():
    req = {"tenant_id": "shop-1", "prompt_version": "3", "model": "m"}
    key = p03.exact_key(req, "Where is  my order?")
    assert key == p03.exact_key(req, "where is my order")
    assert key != p03.exact_key({**req, "tenant_id": "shop-2"}, "where is my order")
    assert key != p03.exact_key({**req, "prompt_version": "4"}, "where is my order")


# ---------- Project 4 ----------

def test_a_chunk_in_both_lists_wins():
    fused = p04.rrf([["a", "b"], ["b", "c"]])
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_linear_fusion_uses_the_weights():
    dense, sparse = {"a": 0.9, "b": 0.1}, {"b": 12.0, "c": 3.0}
    assert p04.linear_fusion(dense, sparse, alpha=0.7)[0] == ("a", 0.7)
    assert p04.linear_fusion(dense, sparse, alpha=0.2)[0][0] == "b"


# ---------- Project 5 ----------

def test_the_breaker_opens_waits_and_lets_one_probe_through(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(p05.time, "monotonic", lambda: now[0])
    b = p05.Breaker()
    for _ in range(19):
        b.record(False)
    assert b.allow()                 # 19 calls are too few to decide
    b.record(False)
    assert b.state == "open" and not b.allow()
    now[0] += 30
    assert b.allow() and not b.allow()  # exactly one probe
    b.record(True)
    assert b.state == "closed" and b.allow()


# ---------- Project 6 ----------

@pytest.mark.parametrize("context, tool, args, tainted, action", [
    ("screen_upload", "send_email", {"to": "hr@shop.example"}, True, "block"),
    ("recruiter_chat", "fetch_url", {}, True, "block"),
    ("recruiter_chat", "send_email", {"to": "x@evil.example"}, False, "block"),
    ("recruiter_chat", "send_email", {"to": "hr@shop.example"}, False, "confirm"),
    ("recruiter_chat", "summarize", {}, True, "allow"),
    ("unknown_context", "summarize", {}, False, "block"),
])
def test_the_rules_decide_not_the_model(context, tool, args, tainted, action):
    assert p06.check(context, tool, args, tainted, {"hr@shop.example"}).action == action


# ---------- Project 7 ----------

@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM orders WHERE total > 5 AND status = 'paid'",
    "SELECT CASE WHEN total > 5 THEN 1 ELSE 0 END FROM orders",
    "WITH x AS (SELECT * FROM orders) SELECT count(*) FROM x",
    "SELECT * FROM orders WHERE created_at >= CURRENT_DATE - INTERVAL '7 days'",
    "SELECT total / NULLIF(items, 0) FROM orders",
])
def test_normal_questions_get_through_with_a_limit(sql):
    validate = pytest.importorskip("p07_sql_check").validate
    assert validate(sql).endswith("LIMIT 1000")


def test_a_small_limit_stays_and_a_huge_one_is_cut():
    validate = pytest.importorskip("p07_sql_check").validate
    assert validate("SELECT * FROM orders LIMIT 5").endswith("LIMIT 5")
    assert validate("SELECT * FROM orders LIMIT 100000000").endswith("LIMIT 1000")


@pytest.mark.parametrize("sql, rule", [
    ("SELECT * FROM orders WHERE name = 'O'Brien'", "R1"),  # unclosed quote
    ("SELECT FROM WHERE", "R1"),
    ("DELETE FROM orders", "R3"),
    ("SELECT 1; SELECT 2", "R2"),
    ("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d", "R4"),
    ("SELECT * INTO y FROM orders", "R4"),
    ("SELECT pg_sleep(10)", "R5"),
    ("SELECT * FROM salaries", "R6"),
    ("SELECT * FROM pg_catalog.pg_user", "R6"),
    ("SELECT * FROM orders FETCH FIRST 999999 ROWS ONLY", "R7"),
])
def test_everything_else_is_refused_with_the_name_of_the_rule(sql, rule):
    validate = pytest.importorskip("p07_sql_check").validate
    with pytest.raises(ValueError, match=rule):
        validate(sql)


# ---------- Project 8 ----------

def test_a_value_is_found_on_the_page_or_reported_as_missing(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    import p08_find_value as p08
    path = str(tmp_path / "invoice.pdf")
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Total due: $1,250.40 USD")
        doc.save(path)
    words = p08.page_words(path)
    assert p08.locate("1250.40", words)["match"] == "found"
    assert p08.locate("due: 1250.40", words)["page"] == 0
    assert p08.locate("1250.41", words) == {"match": "none"}


# ---------- Project 9 ----------

def test_the_judge_report_and_the_corrected_rate():
    pytest.importorskip("sklearn")
    import p09_judge_report as p09
    human = [1] * 80 + [0] * 20
    judge = [1] * 72 + [0] * 8 + [0] * 16 + [1] * 4
    report = p09.judge_report(human, judge)
    assert report["tpr"] == 0.9 and report["tnr"] == 0.8
    low, high = p09.bootstrap_ci(human, judge, "tnr", n_boot=200)
    assert low < 0.8 < high
    # 76 of 100 pass for the judge, but 80 are really good
    assert p09.corrected_pass_rate(0.76, 0.9, 0.8) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        p09.corrected_pass_rate(0.5, 0.5, 0.5)


# ---------- Project 10 ----------

def test_only_commits_that_change_code_and_docs_are_candidates(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c",
                        "user.email=t@example.com", *args], check=True, capture_output=True)

    def commit(message, **files):
        for name, text in files.items():
            path = tmp_path / name.replace("__", "/").replace("_dot_", ".")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-m", message)

    git("init")
    commit("start", app_dot_py="1", docs__a_dot_md="1")   # the root is skipped
    commit("code only", app_dot_py="2")
    commit("both", app_dot_py="3", docs__a_dot_md="3")
    commit("test and docs", tests__t_dot_py="1", docs__a_dot_md="4")
    cases = p10.co_changes(str(tmp_path))
    assert [c["subject"] for c in cases] == ["both"]
    assert cases[0]["code"] == ["app.py"] and cases[0]["docs"] == ["docs/a.md"]


# ---------- Project 14 ----------

def test_the_model_can_only_choose_a_template():
    class Driver:
        def execute_query(self, query, params, database_):
            self.query, self.params = query, params
            return [], None, None

    driver = Driver()
    assert p14.run_template(driver, "officers_of_subsidiaries",
                            {"cik": "0000320193", "limit": 20}) == []
    assert "$cik" in driver.query and driver.params["limit"] == 20
    with pytest.raises(ValueError):
        p14.run_template(driver, "MATCH (n) DETACH DELETE n", {})


# ---------- Project 16 ----------

def test_a_span_keeps_the_input_the_output_and_the_error():
    p16.SPANS.clear()

    @p16.span("search")
    def search(q):
        return {"ok": [q]}[q]

    assert search("ok", trace_id="t1") == ["ok"]
    with pytest.raises(KeyError):
        search("bad", trace_id="t2")
    good, bad = p16.SPANS
    assert good["output"] == "['ok']" and good["trace_id"] == "t1"
    assert bad["error"].startswith("KeyError") and "output" not in bad


# ---------- Project 17 ----------

def test_a_user_stays_in_the_same_group_when_the_share_grows():
    p17 = pytest.importorskip("p17_rollout")
    users = [f"user-{i}" for i in range(5000)]
    at_1 = {u for u in users if p17.bucket(u, "prompt-7") < 1 * 100}
    at_50 = {u for u in users if p17.bucket(u, "prompt-7") < 50 * 100}
    assert at_1 < at_50 and 0.45 < len(at_50) / len(users) < 0.55


def test_not_worse_than_a_margin_needs_enough_cases():
    p17 = pytest.importorskip("p17_rollout")
    assert p17.non_inferior(400, 1000, 400, 1000, margin=0.01)[0] is False
    assert p17.non_inferior(11880, 29700, 11880, 29700, margin=0.01)[0] is True
