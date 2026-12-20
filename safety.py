import duckdb


class UnsafeSQL(ValueError):
    """Raised when a query is not a single read-only SELECT."""


def validate_sql(sql: str) -> str:
    """Return the cleaned SQL if it is exactly one SELECT statement, otherwise raise UnsafeSQL."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("empty query")
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as e:
        raise UnsafeSQL(f"could not parse query: {e}")
    if len(statements) != 1:
        raise UnsafeSQL("only one statement is allowed")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise UnsafeSQL(f"only SELECT queries are allowed, got {statements[0].type}")
    return sql