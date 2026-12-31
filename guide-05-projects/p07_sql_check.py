import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope

ALLOWED_TABLES = {"orders", "order_items", "customers", "products"}
SCHEMAS = {"", "public"}                      # "" = unqualified name
ALLOWED_FUNCS = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Round,
                 exp.Coalesce, exp.Nullif, exp.Cast, exp.Extract,
                 exp.And, exp.Or, exp.Exists, exp.Case, exp.If,
                 exp.DateTrunc, exp.TimestampTrunc, exp.CurrentDate,
                 exp.CurrentTimestamp, exp.RowNumber, exp.Lower, exp.Upper)
WRITES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create,
          exp.Drop, exp.Alter, exp.Command, exp.Into, exp.Copy,
          exp.Lock)                                  # FOR UPDATE

def validate(sql: str, dialect: str = "postgres", max_rows: int = 1000) -> str:
    """Return safe, LIMIT-ed SQL, or raise ValueError naming the rule."""
    try:
        trees = [t for t in sqlglot.parse(sql, read=dialect) if t is not None]
    except SqlglotError as e:                     # also an unclosed quote
        raise ValueError(f"R1 unparseable: {str(e).splitlines()[0]}")
    if len(trees) != 1:
        raise ValueError("R2 exactly one statement")
    tree = trees[0]
    if not isinstance(tree, exp.Query):           # SELECT, UNION, ...
        raise ValueError(f"R3 not a query: {type(tree).__name__}")
    for node in tree.walk():
        if isinstance(node, WRITES):              # also inside CTEs
            raise ValueError(f"R4 write or DDL: {type(node).__name__}")
        if isinstance(node, exp.Func) and not isinstance(node, ALLOWED_FUNCS):
            raise ValueError(f"R5 function not allowed: {node.sql()[:40]}")
    for scope in traverse_scope(tree):            # resolves CTE names
        for t in scope.sources.values():
            if isinstance(t, exp.Table) and (
                    t.db not in SCHEMAS or t.name not in ALLOWED_TABLES):
                raise ValueError(f"R6 table not allowed: {t.sql()}")
    limit = tree.args.get("limit")
    if isinstance(limit, exp.Fetch):
        raise ValueError("R7 use LIMIT, not FETCH")
    if (not limit or not limit.expression.is_int     # none, or too high
            or int(limit.expression.name) > max_rows):
        tree = tree.limit(max_rows)
    return tree.sql(dialect=dialect)
