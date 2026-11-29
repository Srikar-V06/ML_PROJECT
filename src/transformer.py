"""Train-fitted origination feature transformer shared by training and inference."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler


class LoanTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns.tolist()
        self.missing_ = X.columns[X.isna().any()].tolist()
        self.empty_ = X.columns[X.isna().all()].tolist()
        active = X.drop(columns=self.empty_)
        self.numeric_ = active.select_dtypes("number").columns.tolist()
        cats = active.columns.difference(self.numeric_, sort=False)
        self.low_ = [c for c in cats if active[c].nunique() <= 32]
        high = [c for c in cats if c not in self.low_]
        self.frequency_ = {c: X[c].fillna("Missing").value_counts(normalize=True).to_dict()
                           for c in high}
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        if self.low_:
            categories = [sorted(set(X[c].dropna()) | {"Missing"}) for c in self.low_]
            self.encoder_.set_params(categories=categories).fit(X[self.low_].fillna("Missing"))
        self.stats_, self.powers_ = {}, {}
        for c in self.numeric_:
            s = X[c]
            lo, hi = s.quantile([.01, .99])
            median = s.median()
            before = s.fillna(median).skew()
            clipped = s.clip(lo, hi).fillna(np.clip(median, lo, hi))
            method = "identity"
            if abs(before) > 1 and clipped.nunique() > 1:
                if s.min() >= 0:
                    method = "log1p"
                else:
                    method = "yeo-johnson"
                    self.powers_[c] = PowerTransformer(standardize=False).fit(clipped.to_numpy()[:, None])
            self.stats_[c] = dict(lower=float(lo), upper=float(hi), median=float(median),
                                  capped=int(((s < lo) | (s > hi)).sum()), method=method,
                                  skew_before=float(before))
            self.stats_[c]["skew_after"] = float(pd.Series(self._numeric(c, s)).skew())
        self.scaler_ = StandardScaler().fit(self._continuous(X))
        self.names_ = (self.numeric_ + [c + "_frequency" for c in high]
                       + [c + "_is_missing" for c in self.missing_]
                       + (list(self.encoder_.get_feature_names_out()) if self.low_ else []))
        return self

    def _numeric(self, c, series):
        s = self.stats_[c]
        values = series.fillna(s["median"]).clip(s["lower"], s["upper"]).to_numpy(dtype=float)
        if s["method"] == "log1p":
            return np.log1p(values)
        if c in self.powers_:
            return self.powers_[c].transform(values[:, None]).ravel()
        return values

    def _continuous(self, X):
        columns = [self._numeric(c, X[c]) for c in self.numeric_]
        columns.extend(X[c].fillna("Missing").map(freq).fillna(0).to_numpy()
                       for c, freq in self.frequency_.items())
        return np.column_stack(columns)

    def transform(self, X):
        X = X[self.columns_]
        blocks = [self.scaler_.transform(self._continuous(X)).astype(np.float32),
                  X[self.missing_].isna().to_numpy(dtype=np.float32)]
        if self.low_:
            blocks.append(self.encoder_.transform(X[self.low_].fillna("Missing")))
        return np.column_stack(blocks)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names_)
