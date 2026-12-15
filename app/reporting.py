from pathlib import Path
from datetime import datetime
import json
import pandas as pd
import matplotlib.pyplot as plt
from app.config import ARTIFACTS_DIR

def create_charts(df: pd.DataFrame, run_id: str):
    chart_dir=ARTIFACTS_DIR/run_id
    chart_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    numeric=df.select_dtypes(include="number")
    for col in numeric.columns[:6]:
        values=df[col].dropna()
        if values.empty: continue
        fig,ax=plt.subplots(figsize=(7,4))
        ax.hist(values, bins=30)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(str(col)); ax.set_ylabel("Frequency")
        fig.tight_layout()
        path=chart_dir/f"{col[:40].replace('/','_')}_distribution.png"
        fig.savefig(path,dpi=130); plt.close(fig); paths.append(path)
    if len(numeric.columns)>=2:
        corr=numeric.corr(numeric_only=True)
        fig,ax=plt.subplots(figsize=(7,5))
        image=ax.imshow(corr,aspect="auto",vmin=-1,vmax=1)
        ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=45,ha="right")
        ax.set_yticks(range(len(corr.columns)),corr.columns)
        ax.set_title("Numeric feature correlation")
        fig.colorbar(image,ax=ax,label="Pearson correlation")
        fig.tight_layout()
        path=chart_dir/"correlation_matrix.png"; fig.savefig(path,dpi=130); plt.close(fig); paths.append(path)
    return paths

def write_markdown_report(report: dict, run_id: str):
    path=ARTIFACTS_DIR/run_id/"analysis_report.md"
    path.parent.mkdir(parents=True,exist_ok=True)
    p=report["dataset_profile"]; q=report["data_quality"]; eda=report["exploratory_analysis"]
    lines=["# Autonomous Data Analyst — Analysis Report","",
      f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}","",
      "## Executive summary","",
      f"- Dataset size: **{p['rows']:,} rows × {p['columns']} columns**",
      f"- Duplicate rows: **{p['duplicate_rows']:,}**",
      f"- Automated data-quality flags: **{q['issue_count']}**","",
      "## Key findings",""]
    lines += [f"- {x}" for x in report["key_findings"]] or ["- No findings."]
    lines += ["","## Data quality",""]
    if q["issues"]:
        for issue in q["issues"]: lines.append(f"- `{issue['type']}` — {json.dumps(issue,default=str)}")
    else: lines.append("No issues detected by the configured checks.")
    lines += ["","## Numeric summaries",""]
    for col,stats in eda["numeric_distributions"].items():
        lines.append(f"### {col}")
        lines.append(", ".join(f"{k}: {v}" for k,v in stats.items()))
        lines.append("")
    lines += ["## AI analyst interpretation","",report["ai_interpretation"],"",
      "## Methodology and limitations","",
      "- Outliers are flagged using the 1.5×IQR rule; this is a screening heuristic, not proof of erroneous data.",
      "- Correlation measures linear association and does not establish causality.",
      "- Automated checks do not replace domain-specific validation or human review.",
      "- No source data is modified by the analysis pipeline.",""]
    path.write_text("\n".join(lines),encoding="utf-8")
    return path
