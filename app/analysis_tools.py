"""Safe, bounded Python analysis tools. No arbitrary user-supplied code is executed."""
from __future__ import annotations
import json
import math
import re
from typing import Any
import numpy as np
import pandas as pd
from langchain_core.tools import tool

def _json_safe(value: Any):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value

def build_tools(df: pd.DataFrame, sql_runner):
    """Create tools scoped to the currently uploaded dataset."""
    @tool
    def get_dataset_profile() -> str:
        """Return row count, column names, data types, missing values and basic statistics."""
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": [{"name": c, "dtype": str(df[c].dtype),
                         "missing": int(df[c].isna().sum()),
                         "missing_pct": round(float(df[c].isna().mean() * 100), 2),
                         "unique": int(df[c].nunique(dropna=True))}
                        for c in df.columns],
            "numeric_summary": df.describe(include=[np.number]).round(3).to_dict()
                if len(df.select_dtypes(include=np.number).columns) else {},
        }
        return json.dumps(profile, default=_json_safe)

    @tool
    def run_readonly_sql(query: str) -> str:
        """Run a read-only SQL SELECT query against the uploaded table named dataset. Use only SELECT."""
        if not re.match(r"^\s*(SELECT|WITH)\b", query, flags=re.I):
            return "Rejected: only read-only SELECT queries are allowed."
        if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|COPY|INSTALL|LOAD)\b", query, re.I):
            return "Rejected: query contains a prohibited SQL operation."
        try:
            result = sql_runner(query)
            return result.to_json(orient="records", date_format="iso")
        except Exception as exc:
            return f"SQL error: {type(exc).__name__}: {exc}"

    @tool
    def compare_numeric_columns(column_a: str, column_b: str) -> str:
        """Calculate correlation and pairwise sample size for two numeric columns."""
        if column_a not in df.columns or column_b not in df.columns:
            return "One or both columns do not exist."
        if not pd.api.types.is_numeric_dtype(df[column_a]) or not pd.api.types.is_numeric_dtype(df[column_b]):
            return "Both columns must be numeric."
        pair = df[[column_a, column_b]].dropna()
        corr = pair[column_a].corr(pair[column_b]) if len(pair) > 1 else None
        return json.dumps({"column_a": column_a, "column_b": column_b,
                           "pearson_correlation": _json_safe(corr),
                           "paired_rows": len(pair)})
    return [get_dataset_profile, run_readonly_sql, compare_numeric_columns]
