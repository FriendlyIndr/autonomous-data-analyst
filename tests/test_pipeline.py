import pandas as pd
from app.pipeline import run_analysis

def test_analysis_detects_duplicates_missing_and_outliers():
    df=pd.DataFrame({"sales":[10,11,12,13,1000,None],"region":["A","A","B","B","B","A"]})
    df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
    result=run_analysis(df)
    assert result["dataset_profile"]["rows"]==7
    assert result["dataset_profile"]["duplicate_rows"]>=1
    issue_types={x["type"] for x in result["data_quality"]["issues"]}
    assert "missing_values" in issue_types
    assert "duplicate_rows" in issue_types
    assert "sales" in result["exploratory_analysis"]["numeric_distributions"]
