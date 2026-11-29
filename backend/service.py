"""Load the course artifacts once and score raw loans with their saved estimators."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.models.common import ALL_KEYS, BASELINE, DATA, METRICS, MODELS, ROOT

ART = ROOT / "artifacts"
PRESET_NAMES = ("Low-Risk Prime Applicant", "Moderate-Risk Applicant",
                "High-Risk Distressed Applicant", "Sparse / Missing-Info Applicant")
LABELS = {"loan_amnt":"Loan amount", "int_rate":"Interest rate", "term":"Loan term",
          "annual_inc":"Annual income", "dti":"Debt-to-income ratio", "sub_grade":"Loan subgrade",
          "fico_range_low":"FICO range minimum", "acc_open_past_24mths":"Accounts opened in 24 months",
          "revol_util":"Revolving utilization", "tot_cur_bal":"Total current balance",
          "num_rev_tl_bal_gt_0":"Revolving accounts with a balance", "emp_title":"Employment title"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(model, X):
    if hasattr(model, "booster_"):
        return model.booster_.predict(X, num_threads=4)
    return model.predict_proba(X)[:, 1]


class Observatory:
    def __init__(self):
        self.pre = joblib.load(MODELS / "preprocessor.joblib")
        self.models = {k:joblib.load(MODELS / f"{k}.joblib") for k in ALL_KEYS}
        self.audit = read(METRICS / "preprocessing_summary.json")
        self.tuning = read(METRICS / "tuning_summary.json")
        visuals = read(ART / "analysis/prediction_visuals.json")
        efficiency = read(ART / "analysis/efficiency_analysis.json")
        self.metrics = {k:{**v, "efficiency":efficiency["models"][k]} for k,v in visuals["models"].items()}
        ref = read(METRICS / f"{BASELINE}.json")
        self.tuning = {k:{**v, "is_baseline":False} for k,v in self.tuning.items()}
        self.tuning[BASELINE] = {"is_baseline":True, "tuning_status":ref["tuning_status"]}
        studies = read(ART / "analysis/ablation_studies.json")
        report = (ROOT / "docs/ANALYSIS_REPORT.md").read_text(encoding="utf-8")
        insights = [line.replace("**","") for line in report.splitlines()
                    if line.startswith(("Removing explicit missingness", "The 95% budget", "**Production candidate"))]
        self.analysis = {**studies, "efficiency":efficiency, "insights":insights}
        self.overview = {"audit":self.audit,"test_default_rate":visuals["default_rate"],
                         "excluded_fields":["id","member_id","issue_d","target"],
                         "eda":read(ART / "eda/eda_summary.json")}
        parquet, = (ROOT / "data/raw").rglob("sample.parquet")
        raw = pd.read_parquet(parquet).set_index("id")
        train = raw.loc[np.load(DATA / "id_train.npy"),self.pre.columns_]
        test = raw.loc[np.load(DATA / "id_test.npy"),self.pre.columns_]
        groups = studies["full_groups"]["raw"]
        # Rank each raw field by its strongest native derived feature across the nine models.
        ranks = dict.fromkeys(groups,0.)
        for scores in studies["importance"]["native"].values():
            used=set()
            for name in sorted(scores,key=scores.get,reverse=True):
                field=max((k for k in groups if name==k or name.startswith(k+"_")),key=len)
                if field not in used and scores[name]>0:
                    used.add(field)
                    ranks[field]+=1/len(used)
        primary=sorted(ranks,key=ranks.get,reverse=True)[:12]
        self.fields={}
        for key in self.pre.columns_:
            col=train[key].dropna()
            numeric=pd.api.types.is_numeric_dtype(train[key])
            spec=dict(key=key,label=LABELS.get(key,key.replace("_"," ").capitalize()),
                      group=groups[key],nullable=True,dtype="number" if numeric else "category")
            if numeric:
                spec.update(default=float(col.median()) if len(col) else None,
                            min=float(col.min()) if len(col) else None,max=float(col.max()) if len(col) else None,
                            step=1 if len(col) and (col % 1 == 0).all() else "any")
            else:
                if pd.api.types.is_datetime64_any_dtype(train[key]):
                    col=col.dt.strftime("%Y-%m-%d")
                    spec["dtype"]="date"
                counts=col.value_counts()
                spec.update(default=str(counts.index[0]) if len(counts) else None,
                            options=[str(v) for v in counts.index[:60]],open_vocabulary=len(counts)>60)
            self.fields[key]=spec
        self.defaults={k:v["default"] for k,v in self.fields.items()}
        self.schema={"primary_features":[self.fields[k] for k in primary],"advanced_features":{
            group:[v for k,v in self.fields.items() if v["group"]==group and k not in primary]
            for group in dict.fromkeys(groups.values())}}
        prob=np.asarray(read(METRICS/"catboost.json")["y_prob"])
        indices=[int(np.argmin(abs(prob-np.quantile(prob,q)))) for q in (.05,.50,.95)]
        indices.append(int(np.argmax(test[self.pre.missing_].isna().sum(axis=1))))
        self.presets=[]
        for name,i in zip(PRESET_NAMES,indices):
            values=json.loads(test.iloc[i].to_json(date_format="iso"))
            for k,v in values.items():
                if self.fields[k]["dtype"]=="date" and v:
                    values[k]=v[:10]
            if name==PRESET_NAMES[-1]:
                for k in ("emp_title","emp_length","revol_util"):
                    values[k]=None
            self.presets.append(dict(name=name,features=values))

    def predict(self, model_name, features):
        if model_name!="all" and model_name not in self.models:
            raise HTTPException(422,"Unknown model")
        if features.keys()-self.fields.keys():
            raise HTTPException(422,"Unknown input fields: "+", ".join(sorted(features.keys()-self.fields.keys())))
        values=self.defaults.copy()
        for k,v in features.items():
            if v is None or isinstance(v,str) and not v.strip():
                values[k]=None
            elif self.fields[k]["dtype"]=="number":
                try:
                    number=float(v)
                    if not np.isfinite(number) or isinstance(v,bool):
                        raise ValueError
                except (ValueError,TypeError,OverflowError):
                    raise HTTPException(422,f"{k} must be a finite number")
                values[k]=number
            elif isinstance(v,str):
                values[k]=v.strip()
            else:
                raise HTTPException(422,f"{k} must be text or null")
        changed=[k for k,v in values.items() if v!=self.defaults[k]]
        rows=[values]+[{**values,k:self.defaults[k]} for k in changed]
        frame=pd.DataFrame(rows,columns=self.pre.columns_)
        for k in self.pre.numeric_:
            frame[k]=pd.to_numeric(frame[k])
        X=self.pre.transform(frame)
        flags=[k+"_is_missing" for k in self.pre.missing_ if values[k] is None]
        result={}
        for k in self.models if model_name=="all" else (model_name,):
            model=self.models[k]
            start=perf_counter()
            prob=float(score(model,X[:1])[0])
            latency=(perf_counter()-start)*1000
            effects=prob-score(model,X[1:]) if changed and k!=BASELINE else []
            drivers=sorted(({"feature":c,"delta_probability":float(d)} for c,d in zip(changed,effects)
                            if abs(d)>1e-8),key=lambda v:abs(v["delta_probability"]),reverse=True)[:5]
            threshold=self.metrics[k]["metrics"]["tuned"]["threshold"]
            result[k]=dict(is_baseline=k==BASELINE, default_probability=prob,prediction=int(prob>=threshold),threshold=threshold,
                           risk_tier="High" if prob>=threshold else "Low" if prob<threshold/2 else "Medium",
                           inference_ms=latency,missing_flags_triggered=[] if k==BASELINE else flags,top_drivers=drivers)
        return result
