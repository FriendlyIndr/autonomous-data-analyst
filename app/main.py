from __future__ import annotations
import json, uuid
from pathlib import Path
import pandas as pd
import streamlit as st
from app.config import ARTIFACTS_DIR, MAX_ROWS_FOR_ANALYSIS
from app.pipeline import run_analysis, _sql_runner
from app.reporting import create_charts, write_markdown_report
from app.analysis_tools import build_tools

st.set_page_config(page_title="Autonomous Data Analyst",page_icon="📊",layout="wide")
st.title("📊 Autonomous Data Analyst")
st.caption("Upload a CSV, inspect data quality, explore patterns, run read-only SQL, and generate a shareable report.")

with st.sidebar:
    st.header("How it works")
    st.markdown("1. Profile the dataset\\n2. Flag quality issues\\n3. Run exploratory analysis\\n4. Identify patterns and anomalies\\n5. Generate charts and a report")
    st.divider()
    st.caption("Analysis runs locally. Optional Groq integration adds an AI-written interpretation.")

uploaded=st.file_uploader("Choose a CSV file",type=["csv"])
if uploaded:
    try:
        df=pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}"); st.stop()
    if len(df)>MAX_ROWS_FOR_ANALYSIS:
        st.warning(f"Dataset has {len(df):,} rows. Analysis is limited to the first {MAX_ROWS_FOR_ANALYSIS:,} rows.")
        df=df.head(MAX_ROWS_FOR_ANALYSIS).copy()
    st.subheader("Dataset preview")
    st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
    st.dataframe(df.head(20),use_container_width=True)
    if st.button("🚀 Run autonomous analysis",type="primary",use_container_width=True):
        with st.spinner("The analyst is inspecting, profiling and interpreting your dataset..."):
            run_id=uuid.uuid4().hex[:10]
            report=run_analysis(df)
            charts=create_charts(df,run_id)
            md_path=write_markdown_report(report,run_id)
            st.session_state["analysis"]={"report":report,"charts":charts,"md_path":str(md_path),
                                           "run_id":run_id,"df":df}
    result=st.session_state.get("analysis")
    if result:
        report=result["report"]; profile=report["dataset_profile"]
        st.divider(); st.subheader("Analysis results")
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Rows",f"{profile['rows']:,}")
        c2.metric("Columns",profile["columns"])
        c3.metric("Duplicate rows",f"{profile['duplicate_rows']:,}")
        c4.metric("Quality flags",report["data_quality"]["issue_count"])
        tab1,tab2,tab3,tab4,tab5=st.tabs(["Overview","Data quality","EDA & charts","SQL explorer","Final report"])
        with tab1:
            st.markdown("### Key findings")
            for finding in report["key_findings"]: st.markdown(f"- {finding}")
            st.markdown("### Column profile")
            st.dataframe(pd.DataFrame(profile["column_details"]),use_container_width=True)
        with tab2:
            issues=report["data_quality"]["issues"]
            if issues: st.dataframe(pd.DataFrame(issues),use_container_width=True)
            else: st.success("No configured data-quality issues detected.")
        with tab3:
            st.json(report["exploratory_analysis"]["numeric_distributions"])
            for chart in result["charts"]:
                st.image(str(chart),caption=Path(chart).name,use_container_width=True)
        with tab4:
            st.caption("Read-only SQL against the uploaded data, exposed as table `dataset`.")
            query=st.text_area("SQL query",value="SELECT * FROM dataset LIMIT 10",height=100)
            if st.button("Run SQL"):
                if not query.strip().lower().startswith(("select","with")):
                    st.error("Only SELECT or WITH queries are allowed.")
                else:
                    try:
                        sql_result=_sql_runner(df)(query)
                        st.dataframe(sql_result,use_container_width=True)
                    except Exception as exc: st.error(str(exc))
            with st.expander("Available agent tools"):
                st.write("The optional LangChain analyst agent can call `get_dataset_profile`, `run_readonly_sql`, and `compare_numeric_columns`.")
        with tab5:
            st.markdown(report["ai_interpretation"])
            md=Path(result["md_path"]).read_text(encoding="utf-8")
            st.download_button("⬇️ Download Markdown report",md,
                file_name="analysis_report.md",mime="text/markdown")
            st.download_button("⬇️ Download JSON results",json.dumps(report,indent=2,default=str),
                file_name="analysis_results.json",mime="application/json")
else:
    st.info("Upload a CSV to get started.")
    st.markdown("**Tip:** Start with a dataset that has numeric and categorical columns so you can explore distributions, correlations and category concentration.")
