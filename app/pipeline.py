from __future__ import annotations
from typing import TypedDict, Any
import json
import numpy as np
import pandas as pd
from langgraph.graph import StateGraph, END
from app.analysis_tools import build_tools
from app.config import GROQ_API_KEY, GROQ_MODEL, LLM_PROVIDER

class AnalysisState(TypedDict, total=False):
    df: pd.DataFrame
    table_name: str
    profile: dict
    quality: dict
    eda: dict
    insights: list
    narrative: str
    report: dict
    error: str

def _safe(v):
    if pd.isna(v): return None
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (pd.Timestamp,)): return v.isoformat()
    return v

def _profile(df):
    return {
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "column_details": [{
            "name": str(c), "dtype": str(df[c].dtype),
            "missing": int(df[c].isna().sum()),
            "missing_pct": round(float(df[c].isna().mean()*100), 2),
            "unique": int(df[c].nunique(dropna=True))
        } for c in df.columns],
        "numeric_summary": df.describe(include=[np.number]).round(3).to_dict()
            if len(df.select_dtypes(include=np.number).columns) else {},
        "duplicate_rows": int(df.duplicated().sum())
    }

def _quality(df):
    issues = []
    for c in df.columns:
        missing = int(df[c].isna().sum())
        if missing:
            issues.append({"type":"missing_values","column":str(c),"count":missing,
                           "percentage":round(missing/len(df)*100,2) if len(df) else 0})
        if df[c].dtype == "object":
            values = df[c].dropna().astype(str)
            whitespace = int((values != values.str.strip()).sum())
            if whitespace:
                issues.append({"type":"leading_trailing_whitespace","column":str(c),"count":whitespace})
        if df[c].nunique(dropna=True) <= 1 and len(df) > 0:
            issues.append({"type":"constant_or_single_value","column":str(c)})
    dupes = int(df.duplicated().sum())
    if dupes:
        issues.append({"type":"duplicate_rows","count":dupes})
    return {"issues":issues, "issue_count":len(issues)}

def _eda(df):
    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(exclude=np.number)
    distributions = {}
    for c in numeric.columns:
        s = numeric[c].dropna()
        if len(s):
            q1, q3 = s.quantile([.25,.75])
            iqr = q3-q1
            outliers = int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum()) if iqr else 0
            distributions[str(c)] = {"mean":_safe(s.mean()),"median":_safe(s.median()),
                "std":_safe(s.std()),"min":_safe(s.min()),"max":_safe(s.max()),
                "outlier_count_iqr":outliers}
    categories = {}
    for c in categorical.columns:
        counts = df[c].astype("string").value_counts(dropna=False).head(10)
        categories[str(c)] = [{"value":str(k),"count":int(v)} for k,v in counts.items()]
    corr = numeric.corr(numeric_only=True).round(3).replace({np.nan:None}).to_dict() if len(numeric.columns)>1 else {}
    return {"numeric_distributions":distributions,"top_categories":categories,"correlations":corr}

def _deterministic_insights(profile, quality, eda):
    insights=[]
    if profile["duplicate_rows"]:
        insights.append(f"{profile['duplicate_rows']:,} duplicate rows were found.")
    for issue in quality["issues"]:
        if issue["type"]=="missing_values":
            insights.append(f"'{issue['column']}' has {issue['percentage']}% missing values ({issue['count']:,} rows).")
    for col, stats in eda["numeric_distributions"].items():
        if stats["outlier_count_iqr"]:
            insights.append(f"'{col}' has {stats['outlier_count_iqr']:,} potential outliers using the 1.5×IQR rule.")
    for col, values in eda["top_categories"].items():
        if values and values[0]["count"] > 0:
            share=values[0]["count"]/max(profile["rows"],1)*100
            if share >= 80:
                insights.append(f"'{col}' is highly concentrated: its most common value represents {share:.1f}% of rows.")
    corr=eda.get("correlations",{})
    cols=list(corr)
    for i,a in enumerate(cols):
        for b in cols[i+1:]:
            value=corr[a].get(b)
            if value is not None and abs(value)>=.7:
                insights.append(f"'{a}' and '{b}' have a strong linear correlation (r={value:.2f}); this is association, not causation.")
    if not insights: insights.append("No high-priority issues or strong patterns were detected by the initial automated checks.")
    return insights

def _sql_runner(df):
    try:
        import duckdb
        con=duckdb.connect(database=":memory:")
        con.register("dataset",df)
        def run(query): return con.execute(query).df()
        return run
    except Exception:
        def unavailable(query):
            raise RuntimeError("DuckDB is unavailable. Install dependencies from requirements.txt.")
        return unavailable

def _agent_narrative(df, profile, quality, eda, insights):
    if LLM_PROVIDER != "groq" or not GROQ_API_KEY:
        return "LLM narrative disabled. The report uses deterministic statistical findings. Set LLM_PROVIDER=groq and GROQ_API_KEY to enable AI-generated interpretation."
    try:
        from langchain_groq import ChatGroq
        from langgraph.prebuilt import create_react_agent

        tools=build_tools(df, _sql_runner(df))
        model=ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)
        agent = create_react_agent(model, tools)
        
        prompt = (
            "You are a careful senior data analyst. Analyze the supplied dataset summary. "
            "Use tools when useful. Do not claim causation, do not invent business context, "
            "and clearly label limitations. Return concise executive interpretation, "
            "3-6 findings, and recommended next analyses.\n\n"
            f"PROFILE:\n{json.dumps(profile, default=_safe)[:12000]}\n"
            f"QUALITY:\n{json.dumps(quality, default=_safe)[:8000]}\n"
            f"EDA:\n{json.dumps(eda, default=_safe)[:12000]}\n"
            f"INITIAL FINDINGS:\n{json.dumps(insights)}"
        )
        result=agent.invoke({"messages":[{"role":"user","content":prompt}]})
        messages=result.get("messages",[])
        return str(messages[-1].content) if messages else "The agent returned no narrative."
    except Exception as exc:
        return f"AI narrative unavailable ({type(exc).__name__}: {exc}). Deterministic analysis is still complete."

def run_analysis(df: pd.DataFrame):
    """Execute the LangGraph analysis workflow for one in-memory DataFrame."""
    # Define the nodes of the analysis graph, each node computes part of the analysis and passes state to the next node.
    def inspect_node(state):
        return {"profile":_profile(state["df"])}
    
    def quality_node(state):
        return {"quality":_quality(state["df"])}
    
    def eda_node(state):
        return {"eda":_eda(state["df"])}
    
    def insight_node(state):
        return {"insights":_deterministic_insights(state["profile"],state["quality"],state["eda"])}
    
    def agent_node(state):
        return {"narrative":_agent_narrative(state["df"],state["profile"],state["quality"],state["eda"],state["insights"])}
    
    def report_node(state):
        report={"dataset_profile":state["profile"],"data_quality":state["quality"],
                "exploratory_analysis":state["eda"],"key_findings":state["insights"],
                "ai_interpretation":state["narrative"]}
        return {"report":report}
    
    graph=StateGraph(AnalysisState)

    graph.add_node("inspect_dataset",inspect_node)
    graph.add_node("check_data_quality",quality_node)
    graph.add_node("perform_eda",eda_node)
    graph.add_node("identify_insights",insight_node)
    graph.add_node("run_analyst_agent",agent_node)
    graph.add_node("generate_report",report_node)

    graph.set_entry_point("inspect_dataset")

    graph.add_edge("inspect_dataset","check_data_quality")
    graph.add_edge("check_data_quality","perform_eda")
    graph.add_edge("perform_eda","identify_insights")
    graph.add_edge("identify_insights","run_analyst_agent")
    graph.add_edge("run_analyst_agent","generate_report")
    graph.add_edge("generate_report",END)

    result=graph.compile().invoke({"df":df})
    return result["report"]
