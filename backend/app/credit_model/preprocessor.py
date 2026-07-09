"""
preprocessor.py
================

Convert raw Give Me Some Credit inputs (10 original columns) into the exact
feature schema used by the deployed CrediGuide LightGBM model.

The preprocessor supports two training styles:
1) The original 26 engineered features.
2) The newer DFS/feature-selection pipeline where feature_cols.pkl may contain
   composite feature names such as "DebtRatio / UtilizationToIncomeRatio" or
   "LoanToAssetRatio * UtilizationToIncomeRatio".

Important artifacts expected in artifact_dir:
- feature_cols.pkl              : final model feature names, in training order
- preprocess_params.json/.pkl   : fitted caps, medians and defaults (optional)
- income_imputer.pkl or rf_model.pkl : RF income imputer (optional)
- signed_log_cols.json/.pkl     : columns that received signed log transform
                                  during training (optional, needed if model
                                  was trained after signed-log skew handling)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import json
import math
import warnings

import joblib
import numpy as np
import pandas as pd


RAW_COLS: List[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# API/Pydantic-friendly aliases. The UI can keep using the original names.
KEY_ALIASES: Dict[str, str] = {
    "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
}

DEFAULT_26_FEATURES: List[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "dep_missing",
    "income_missing",
    "DebtRatio_imp",
    "TotalPastDueIncidents",
    "SevereDelinquencyRatio",
    "DisposableIncome",
    "HasSevereDelinquency",
    "HighUtilizationFlag",
    "LowIncomeFlag",
    "MultipleDelinquencyFlag",
    "EstimatedMonthlyDebtPayment_log",
    "UtilizationToIncomeRatio_log",
    "LoanToAssetRatio_log",
    "DisposableIncome_negative",
    "AgeGroup_Elderly_60+",
    "AgeGroup_MiddleAge_36-45",
    "AgeGroup_Senior_46-59",
    "AgeGroup_Young_18-25",
]


@dataclass
class PreprocessParams:
    # Missing handling defaults
    dependents_mode: float = 0.0
    age_median: float = 52.0

    # Outlier caps fitted from training data / report
    util_p99: float = 1.0939
    debt_p99: float = 4985.100000000006
    debt_p1: float = 0.0
    income_p99: float = 23200.0
    open_lines_p98: float = 22.0

    pastdue_30_59_p98: float = 3.0
    pastdue_60_89_p98: float = 1.0
    pastdue_90_p98: float = 2.0

    real_estate_cap: float = 5.0
    dependents_cap: float = 5.0

    # LowIncomeFlag threshold, fitted after cleaning/imputation
    income_median: float = 4475.0

    # Numeric safety
    eps: float = 1e-9

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------
def _load_json_or_pkl(path: Path) -> Any:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return joblib.load(str(path))


def _normalize_raw_keys(raw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        out[KEY_ALIASES.get(k, k)] = v
    return out


def _coerce_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _assign_age_group(age: float) -> str:
    if pd.isna(age):
        return "Adult_26-35"
    if age <= 25:
        return "Young_18-25"
    if age <= 35:
        return "Adult_26-35"
    if age <= 45:
        return "MiddleAge_36-45"
    if age <= 59:
        return "Senior_46-59"
    return "Elderly_60+"


def _safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    """Division compatible with DFS output: division by 0 becomes NaN."""
    denom = b.replace(0, np.nan)
    out = a / denom
    return out.replace([np.inf, -np.inf], np.nan)


def _signed_log_series(s: pd.Series) -> pd.Series:
    return np.sign(s) * np.log1p(np.abs(s))


def _find_composite_operator(feature_name: str) -> Optional[str]:
    """
    Detect DFS-style binary numeric primitive.

    Operators are searched with spaces around them so that raw names such as
    NumberOfTime30-59DaysPastDueNotWorse are not accidentally split.
    """
    for op in (" / ", " * ", " + ", " - "):
        if op in feature_name:
            return op
    return None


def _as_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, pd.Index):
        return x.tolist()
    if isinstance(x, (list, tuple, set)):
        return list(x)
    return list(x)


class CrediGuidePreprocessor:
    """
    Usage:
        pre = CrediGuidePreprocessor("artifacts")
        features = pre.transform_one(raw_dict_10cols)

    Notes:
        - If feature_cols.pkl contains the old 26 features, this class behaves
          like the previous preprocessor.
        - If feature_cols.pkl contains DFS composite features, this class computes
          them from the base engineered features by parsing names such as
          "A / B", "A * B", "A + B", "A - B".
    """

    def __init__(
        self,
        artifact_dir: Union[str, Path] = "artifacts",
        feature_cols_path: Optional[Union[str, Path]] = None,
        params_path: Optional[Union[str, Path]] = None,
        income_imputer_path: Optional[Union[str, Path]] = None,
        signed_log_cols_path: Optional[Union[str, Path]] = None,
        fill_final_na: bool = True,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.fill_final_na = fill_final_na

        # Final feature columns
        if feature_cols_path is None:
            feature_cols_path = self.artifact_dir / "feature_cols.pkl"
        self.feature_cols: List[str] = DEFAULT_26_FEATURES
        if Path(feature_cols_path).exists():
            self.feature_cols = _as_list(joblib.load(str(feature_cols_path)))

        # Preprocessing params
        if params_path is None:
            json_path = self.artifact_dir / "preprocess_params.json"
            pkl_path = self.artifact_dir / "preprocess_params.pkl"
            if json_path.exists():
                params_path = json_path
            elif pkl_path.exists():
                params_path = pkl_path

        self.params = PreprocessParams()
        if params_path is not None and Path(params_path).exists():
            loaded = _load_json_or_pkl(Path(params_path))
            if isinstance(loaded, PreprocessParams):
                self.params = loaded
            else:
                self.params = PreprocessParams(**dict(loaded))

        # Income imputer. Support both names because older notebooks saved rf_model.pkl.
        self.income_imputer = None
        candidate_imputers: List[Path] = []
        if income_imputer_path is not None:
            candidate_imputers.append(Path(income_imputer_path))
        else:
            candidate_imputers.extend(
                [
                    self.artifact_dir / "income_imputer.pkl",
                    self.artifact_dir / "rf_model.pkl",
                ]
            )
        for path in candidate_imputers:
            if path.exists():
                self.income_imputer = joblib.load(str(path))
                break

        # Columns transformed with signed log during training.
        self.signed_log_cols: List[str] = []
        if signed_log_cols_path is None:
            json_path = self.artifact_dir / "signed_log_cols.json"
            pkl_path = self.artifact_dir / "signed_log_cols.pkl"
            if json_path.exists():
                signed_log_cols_path = json_path
            elif pkl_path.exists():
                signed_log_cols_path = pkl_path

        if signed_log_cols_path is not None and Path(signed_log_cols_path).exists():
            loaded = _load_json_or_pkl(Path(signed_log_cols_path))
            self.signed_log_cols = _as_list(loaded)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def transform_one(self, raw: Dict[str, Any]) -> Dict[str, float]:
        raw = _normalize_raw_keys(raw)
        df = pd.DataFrame([raw])
        out = self.transform_df(df)
        row = out.iloc[0].to_dict()
        result: Dict[str, float] = {}
        for k, v in row.items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                result[k] = np.nan if not self.fill_final_na else 0.0
            else:
                result[k] = float(v)
        return result

    def transform_df(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Transform raw dataframe into final model features."""
        df_raw = df_raw.rename(columns=KEY_ALIASES).copy()

        missing = [c for c in RAW_COLS if c not in df_raw.columns]
        if missing:
            raise ValueError(f"Missing raw columns: {missing}")

        base = self._build_base_features(df_raw)
        final = self._build_final_features(base, self.feature_cols)

        # Apply signed log only to columns that were transformed in training.
        # This is essential for the 71-feature DFS model if it was trained after
        # apply_robust_log_transform(...).
        for col in self.signed_log_cols:
            if col in final.columns:
                final[col] = _signed_log_series(pd.to_numeric(final[col], errors="coerce"))

        final = final.replace([np.inf, -np.inf], np.nan)
        if self.fill_final_na:
            final = final.fillna(0.0)

        # Force numeric dtype and exact order
        final = final.reindex(columns=self.feature_cols)
        for c in final.columns:
            final[c] = pd.to_numeric(final[c], errors="coerce")

        if self.fill_final_na:
            final = final.fillna(0.0)

        return final

    # ------------------------------------------------------------------
    # Step 1: raw -> base engineered feature space
    # ------------------------------------------------------------------
    def _build_base_features(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        df = _coerce_numeric(df_raw, RAW_COLS)
        p = self.params

        # Missing flags
        df["dep_missing"] = df["NumberOfDependents"].isna().astype(int)
        df["income_missing"] = df["MonthlyIncome"].isna().astype(int)

        # Dependents
        df["NumberOfDependents"] = df["NumberOfDependents"].fillna(p.dependents_mode)
        df["NumberOfDependents"] = df["NumberOfDependents"].clip(lower=0, upper=p.dependents_cap)

        # Age
        df["age"] = df["age"].replace(0, p.age_median)
        df["age"] = df["age"].fillna(p.age_median).clip(lower=18, upper=100)

        # DebtRatio and DebtRatio_imp for income imputation and final features
        df["DebtRatio"] = df["DebtRatio"].replace([np.inf, -np.inf], np.nan)
        df["DebtRatio"] = df["DebtRatio"].fillna(p.debt_p1).clip(lower=p.debt_p1, upper=p.debt_p99)
        df["DebtRatio_imp"] = np.log1p(df["DebtRatio"].clip(lower=0, upper=p.debt_p99))

        # Other raw fields needed by income imputer should be cleaned before imputation.
        df["RevolvingUtilizationOfUnsecuredLines"] = (
            df["RevolvingUtilizationOfUnsecuredLines"]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .clip(lower=0, upper=p.util_p99)
        )
        df["NumberOfOpenCreditLinesAndLoans"] = (
            df["NumberOfOpenCreditLinesAndLoans"].fillna(0.0).clip(lower=0, upper=p.open_lines_p98)
        )
        df["NumberRealEstateLoansOrLines"] = (
            df["NumberRealEstateLoansOrLines"].fillna(0.0).clip(lower=0, upper=p.real_estate_cap)
        )
        df["NumberOfTime30-59DaysPastDueNotWorse"] = (
            df["NumberOfTime30-59DaysPastDueNotWorse"].fillna(0.0).clip(lower=0, upper=p.pastdue_30_59_p98)
        )
        df["NumberOfTime60-89DaysPastDueNotWorse"] = (
            df["NumberOfTime60-89DaysPastDueNotWorse"].fillna(0.0).clip(lower=0, upper=p.pastdue_60_89_p98)
        )
        df["NumberOfTimes90DaysLate"] = (
            df["NumberOfTimes90DaysLate"].fillna(0.0).clip(lower=0, upper=p.pastdue_90_p98)
        )

        # MonthlyIncome imputation
        if df["MonthlyIncome"].isna().any():
            if self.income_imputer is not None:
                features_for_imputation = [
                    "age",
                    "RevolvingUtilizationOfUnsecuredLines",
                    "NumberOfOpenCreditLinesAndLoans",
                    "NumberOfTimes90DaysLate",
                    "NumberRealEstateLoansOrLines",
                    "NumberOfTime60-89DaysPastDueNotWorse",
                    "NumberOfTime30-59DaysPastDueNotWorse",
                    "DebtRatio_imp",
                ]
                X_imp = df[features_for_imputation].copy().fillna(0.0)
                pred_income = self.income_imputer.predict(X_imp)
                pred_income = np.maximum(pred_income, 0.0)
                mask = df["MonthlyIncome"].isna().values
                df.loc[df["MonthlyIncome"].isna(), "MonthlyIncome"] = pred_income[mask]
            else:
                df["MonthlyIncome"] = df["MonthlyIncome"].fillna(p.income_median)

        df["MonthlyIncome"] = (
            df["MonthlyIncome"].replace([np.inf, -np.inf], np.nan).fillna(p.income_median).clip(lower=0, upper=p.income_p99)
        )

        # Base engineered features
        df["TotalPastDueIncidents"] = (
            df["NumberOfTime30-59DaysPastDueNotWorse"]
            + df["NumberOfTime60-89DaysPastDueNotWorse"]
            + df["NumberOfTimes90DaysLate"]
        )

        df["SevereDelinquencyRatio"] = _safe_divide(
            df["NumberOfTime60-89DaysPastDueNotWorse"] + df["NumberOfTimes90DaysLate"],
            df["TotalPastDueIncidents"] + 1.0,
        )

        df["EstimatedMonthlyDebtPayment"] = df["DebtRatio"] * df["MonthlyIncome"]
        df["DisposableIncome"] = df["MonthlyIncome"] - df["EstimatedMonthlyDebtPayment"]
        df["DisposableIncomeRatio"] = _safe_divide(df["DisposableIncome"], df["MonthlyIncome"] + 1.0)

        df["UtilizationToIncomeRatio"] = _safe_divide(
            df["RevolvingUtilizationOfUnsecuredLines"], df["MonthlyIncome"] + 1.0
        )
        df["LoanToAssetRatio"] = _safe_divide(
            df["NumberOfOpenCreditLinesAndLoans"], df["NumberRealEstateLoansOrLines"] + 1.0
        )

        df["AgeGroup"] = df["age"].apply(_assign_age_group)

        df["HasSevereDelinquency"] = (df["NumberOfTimes90DaysLate"] > 0).astype(int)
        df["HighUtilizationFlag"] = (df["RevolvingUtilizationOfUnsecuredLines"] > 0.8).astype(int)
        df["LowIncomeFlag"] = (df["MonthlyIncome"] < p.income_median).astype(int)
        df["MultipleDelinquencyFlag"] = (df["TotalPastDueIncidents"] > 3).astype(int)

        df["EstimatedMonthlyDebtPayment_log"] = np.log1p(df["EstimatedMonthlyDebtPayment"].clip(lower=0))
        df["UtilizationToIncomeRatio_log"] = np.log1p(df["UtilizationToIncomeRatio"].clip(lower=0))
        df["LoanToAssetRatio_log"] = np.log1p(df["LoanToAssetRatio"].clip(lower=0))

        df["DisposableIncome_negative"] = (df["DisposableIncome"] < 0).astype(int)

        # One-hot AgeGroup with drop_first=True, base = Adult_26-35
        df["AgeGroup_Elderly_60+"] = (df["AgeGroup"] == "Elderly_60+").astype(int)
        df["AgeGroup_MiddleAge_36-45"] = (df["AgeGroup"] == "MiddleAge_36-45").astype(int)
        df["AgeGroup_Senior_46-59"] = (df["AgeGroup"] == "Senior_46-59").astype(int)
        df["AgeGroup_Young_18-25"] = (df["AgeGroup"] == "Young_18-25").astype(int)

        return df.replace([np.inf, -np.inf], np.nan)

    # ------------------------------------------------------------------
    # Step 2: base feature space -> final feature_cols
    # ------------------------------------------------------------------
    def _build_final_features(self, base: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
        out = pd.DataFrame(index=base.index)
        cache: Dict[str, pd.Series] = {}

        for col in feature_cols:
            out[col] = self._compute_feature(col, base, cache)

        return out

    def _compute_feature(self, name: str, base: pd.DataFrame, cache: Dict[str, pd.Series]) -> pd.Series:
        if name in cache:
            return cache[name]

        if name in base.columns:
            s = pd.to_numeric(base[name], errors="coerce")
            cache[name] = s
            return s

        op = _find_composite_operator(name)
        if op is None:
            warnings.warn(
                f"Feature '{name}' is not available in base features and is not a supported DFS composite. Filled with 0.",
                RuntimeWarning,
            )
            s = pd.Series(0.0, index=base.index)
            cache[name] = s
            return s

        left_name, right_name = name.split(op, 1)
        left = self._compute_feature(left_name, base, cache)
        right = self._compute_feature(right_name, base, cache)

        if op == " / ":
            s = _safe_divide(left, right)
        elif op == " * ":
            s = left * right
        elif op == " + ":
            s = left + right
        elif op == " - ":
            s = left - right
        else:
            raise ValueError(f"Unsupported operator in feature '{name}'")

        s = s.replace([np.inf, -np.inf], np.nan)
        cache[name] = s
        return s

    # ------------------------------------------------------------------
    # Offline helper: fit/save preprocessing artifacts from training data
    # ------------------------------------------------------------------
    def fit_and_save_from_training_df(
        self,
        df_train_raw: pd.DataFrame,
        save_dir: Optional[Union[str, Path]] = None,
        train_income_imputer: bool = True,
        random_state: int = 42,
        signed_log_skew_threshold: Optional[float] = None,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> PreprocessParams:
        """
        Fit preprocessing parameters from the training dataframe and save them.

        If signed_log_skew_threshold is provided, this method also computes and
        saves signed_log_cols.json for the given feature_cols. Use 1.5 to match
        the notebook step apply_robust_log_transform(..., skew_threshold=1.5).
        """
        save_dir = Path(save_dir) if save_dir is not None else self.artifact_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        df = df_train_raw.rename(columns=KEY_ALIASES).copy()
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        missing = [c for c in RAW_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing raw columns in training data: {missing}")

        df = _coerce_numeric(df, RAW_COLS)

        dep_mode = df["NumberOfDependents"].mode(dropna=True)
        dependents_mode = float(dep_mode.iloc[0]) if len(dep_mode) else 0.0

        age_nonzero = df.loc[df["age"] > 0, "age"].dropna()
        age_median = float(age_nonzero.median()) if len(age_nonzero) else 52.0

        util_p99 = float(np.nanpercentile(df["RevolvingUtilizationOfUnsecuredLines"].replace([np.inf, -np.inf], np.nan).dropna(), 99))
        debt_p99 = float(np.nanpercentile(df["DebtRatio"].replace([np.inf, -np.inf], np.nan).dropna(), 99))
        income_p99 = float(np.nanpercentile(df["MonthlyIncome"].replace([np.inf, -np.inf], np.nan).dropna(), 99))
        open_lines_p98 = float(np.nanpercentile(df["NumberOfOpenCreditLinesAndLoans"].dropna(), 98))
        p30 = float(np.nanpercentile(df["NumberOfTime30-59DaysPastDueNotWorse"].dropna(), 98))
        p60 = float(np.nanpercentile(df["NumberOfTime60-89DaysPastDueNotWorse"].dropna(), 98))
        p90 = float(np.nanpercentile(df["NumberOfTimes90DaysLate"].dropna(), 98))

        # Estimate income median after simple imputation/capping, close to the notebook logic.
        income_median_raw = float(
            pd.to_numeric(df["MonthlyIncome"], errors="coerce")
            .fillna(pd.to_numeric(df["MonthlyIncome"], errors="coerce").median())
            .clip(0, income_p99)
            .median()
        )

        params = PreprocessParams(
            dependents_mode=dependents_mode,
            age_median=age_median,
            util_p99=util_p99,
            debt_p99=debt_p99,
            debt_p1=0.0,
            income_p99=income_p99,
            open_lines_p98=open_lines_p98,
            pastdue_30_59_p98=p30,
            pastdue_60_89_p98=p60,
            pastdue_90_p98=p90,
            real_estate_cap=5.0,
            dependents_cap=5.0,
            income_median=income_median_raw,
        )

        if train_income_imputer:
            from sklearn.ensemble import RandomForestRegressor

            df2 = df.copy()
            df2["age"] = df2["age"].replace(0, age_median).fillna(age_median).clip(18, 100)
            df2["DebtRatio"] = (
                df2["DebtRatio"].replace([np.inf, -np.inf], np.nan).fillna(params.debt_p1).clip(params.debt_p1, params.debt_p99)
            )
            df2["DebtRatio_imp"] = np.log1p(df2["DebtRatio"].clip(lower=0, upper=params.debt_p99))

            imputer_cols = [
                "age",
                "RevolvingUtilizationOfUnsecuredLines",
                "NumberOfOpenCreditLinesAndLoans",
                "NumberOfTimes90DaysLate",
                "NumberRealEstateLoansOrLines",
                "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTime30-59DaysPastDueNotWorse",
                "DebtRatio_imp",
            ]

            known = df2[df2["MonthlyIncome"].notna()].copy()
            if len(known) > 0:
                X_train = known[imputer_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                y_train = pd.to_numeric(known["MonthlyIncome"], errors="coerce").fillna(income_median_raw)
                rf = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=random_state,
                    n_jobs=-1,
                )
                rf.fit(X_train, y_train)
                joblib.dump(rf, str(save_dir / "income_imputer.pkl"))
                # Backward-compatible name for older notebooks
                joblib.dump(rf, str(save_dir / "rf_model.pkl"))

        (save_dir / "preprocess_params.json").write_text(params.to_json(), encoding="utf-8")
        joblib.dump(params, str(save_dir / "preprocess_params.pkl"))

        # Save signed-log columns if requested.
        if signed_log_skew_threshold is not None:
            old_params = self.params
            old_feature_cols = self.feature_cols
            old_signed_log_cols = self.signed_log_cols
            old_fill = self.fill_final_na
            try:
                self.params = params
                self.feature_cols = list(feature_cols) if feature_cols is not None else old_feature_cols
                self.signed_log_cols = []
                self.fill_final_na = False
                feature_matrix = self.transform_df(df)
                skew = feature_matrix.skew(numeric_only=True)
                signed_log_cols = skew[skew.abs() > signed_log_skew_threshold].index.tolist()
                (save_dir / "signed_log_cols.json").write_text(
                    json.dumps(signed_log_cols, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                joblib.dump(signed_log_cols, str(save_dir / "signed_log_cols.pkl"))
            finally:
                self.params = old_params
                self.feature_cols = old_feature_cols
                self.signed_log_cols = old_signed_log_cols
                self.fill_final_na = old_fill

        return params
