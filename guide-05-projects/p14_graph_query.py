TEMPLATES = {
    # Hop bounds are literals: Cypher can't take them as parameters.
    "officers_of_subsidiaries": """
        MATCH (p:Person)-[r:OFFICER_OF]->(s:Company)
              -[:SUBSIDIARY_OF*1..2]->(:Company {cik: $cik})
        RETURN p.name AS person, s.name AS company,
               r.source_chunk_id AS chunk_id
        LIMIT $limit""",
}


def run_template(driver, qtype: str, params: dict) -> list[dict]:
    """The model picks qtype and params; it never writes Cypher."""
    if qtype not in TEMPLATES:
        raise ValueError(f"unknown query type: {qtype}")
    records, _, _ = driver.execute_query(
        TEMPLATES[qtype], params, database_="neo4j")
    return [r.data() for r in records]
