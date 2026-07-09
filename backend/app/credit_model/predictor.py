import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import shap


RAW_FEATURES_FOR_QUESTION = [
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

DELINQUENCY_HISTORY_FEATURES = {
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
}


def _is_zero_value(value) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _is_zero_delinquency_feature(feature: str, value) -> bool:
    return feature in DELINQUENCY_HISTORY_FEATURES and _is_zero_value(value)


def _approval_shap_for_display(feature: str, value, shap_value: float) -> float:
    if _is_zero_delinquency_feature(feature, value) and shap_value < 0:
        return abs(shap_value)

    return shap_value


class CrediGuidePredictor:
    def __init__(self, artifact_dir="artifacts"):
        self.model = joblib.load(f"{artifact_dir}/lgb_model.pkl")
        calibrated_model_path = Path(artifact_dir) / "calibrated_model.pkl"
        self.calibrated_model = (
            joblib.load(calibrated_model_path)
            if calibrated_model_path.exists()
            else None
        )
        self.feature_cols = joblib.load(f"{artifact_dir}/feature_cols.pkl")

        with open(f"{artifact_dir}/thresholds.json", "r", encoding="utf-8") as f:
            th = json.load(f)

        # Giữ tên key cũ để tương thích thresholds.json hiện tại
        self.low_upper = th["q1_low_upper"]
        self.medium_upper = th["q2_medium_upper"]
        self.high_upper = th["q3_high_upper"]

        if not (self.low_upper < self.medium_upper < self.high_upper):
            raise ValueError(
                f"Invalid thresholds: {self.low_upper}, "
                f"{self.medium_upper}, {self.high_upper}"
            )

        # RAW margin/log-odds for class 1. Dấu SHAP ổn định hơn probability.
        self.explainer = shap.TreeExplainer(self.model, model_output="raw")

    def risk_band(self, p):
        if p < self.low_upper:
            return "LOW"
        elif p < self.medium_upper:
            return "MEDIUM"
        elif p < self.high_upper:
            return "HIGH"
        else:
            return "VERY_HIGH"

    def _score_from_probability(self, p: float) -> int:
        return int(round(float(p) * 100))

    def _predict_calibrated_probability(self, X: pd.DataFrame) -> float | None:
        if self.calibrated_model is None:
            return None

        # The calibrated sklearn model was fitted on the same feature order, but
        # its stored feature names are sanitized differently from feature_cols.pkl.
        # Passing ndarray avoids name validation while preserving column order.
        proba = self.calibrated_model.predict_proba(X.to_numpy(dtype=float))
        return float(proba[:, 1][0])

    def _build_X(self, features: dict) -> pd.DataFrame:
        X = pd.DataFrame([features]).reindex(columns=self.feature_cols)
        X = X.apply(pd.to_numeric, errors="coerce")

        if X.isna().any().any():
            bad_cols = X.columns[X.isna().any()].tolist()
            raise ValueError(f"NaN detected in model feature columns: {bad_cols}")

        return X

    def _map_model_feature_to_raw_features(self, feature_name: str):
        """
        Map feature của mô hình, bao gồm feature engineered/DFS,
        về raw feature phục vụ sinh câu hỏi nghiệp vụ.
        """
        matched = []

        # Match trực tiếp tên raw feature xuất hiện trong tên feature model
        for raw_feat in RAW_FEATURES_FOR_QUESTION:
            if raw_feat in feature_name:
                matched.append(raw_feat)

        # Map thủ công các feature engineered
        manual_map = {
            "DebtRatio_imp": ["DebtRatio"],
            "TotalPastDueIncidents": [
                "NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
            ],
            "SevereDelinquencyRatio": [
                "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
            ],
            "EstimatedMonthlyDebtPayment": ["DebtRatio", "MonthlyIncome"],
            "DisposableIncome": ["MonthlyIncome", "DebtRatio"],
            "DisposableIncomeRatio": ["MonthlyIncome", "DebtRatio"],
            "UtilizationToIncomeRatio": [
                "RevolvingUtilizationOfUnsecuredLines",
                "MonthlyIncome",
            ],
            "LoanToAssetRatio": [
                "NumberOfOpenCreditLinesAndLoans",
                "NumberRealEstateLoansOrLines",
            ],
            "HasSevereDelinquency": ["NumberOfTimes90DaysLate"],
            "HighUtilizationFlag": ["RevolvingUtilizationOfUnsecuredLines"],
            "LowIncomeFlag": ["MonthlyIncome"],
            "MultipleDelinquencyFlag": [
                "NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
            ],
            "income_missing": ["MonthlyIncome"],
            "dep_missing": ["NumberOfDependents"],
            "AgeGroup": ["age"],
        }

        for key, raw_list in manual_map.items():
            if key in feature_name:
                matched.extend(raw_list)

        # Remove duplicates while preserving order
        out = []
        seen = set()
        for feat in matched:
            if feat not in seen:
                out.append(feat)
                seen.add(feat)

        return out

    def _get_model_shap_1d(self, X: pd.DataFrame) -> np.ndarray:
        """
        Lấy SHAP của class 1/risk ở dạng 1D, robust với nhiều version SHAP.
        """
        shap_default = self.explainer.shap_values(X)

        if isinstance(shap_default, list):
            # Binary classification: class 1 là default/risk
            shap_default = shap_default[1]

        shap_default_1d = np.asarray(shap_default, dtype=float).reshape(-1)

        if len(shap_default_1d) != len(self.feature_cols):
            raise ValueError(
                f"SHAP length mismatch: got {len(shap_default_1d)}, "
                f"expected {len(self.feature_cols)}"
            )

        return shap_default_1d

    def _get_shap_contribs_for_approval(
        self,
        X: pd.DataFrame,
        raw_input: dict | None = None,
        top_k: int = 10,
    ):
        """
        Quy đổi SHAP của model features về raw features để sinh câu hỏi.

        SHAP risk > 0       => tăng xác suất default/rủi ro.
        SHAP approval = -risk SHAP.
        SHAP approval < 0   => làm giảm khả năng duyệt, cần ưu tiên hỏi.
        """
        shap_risk_1d = self._get_model_shap_1d(X)

        # Convert risk contribution to approval contribution
        shap_approval_1d = -shap_risk_1d

        raw_shap = {feat: 0.0 for feat in RAW_FEATURES_FOR_QUESTION}

        for model_feat, sv in zip(self.feature_cols, shap_approval_1d):
            raw_feats = self._map_model_feature_to_raw_features(model_feat)

            if not raw_feats:
                continue

            # Chia đều contribution cho các raw feature liên quan
            share = float(sv) / len(raw_feats)

            for raw_feat in raw_feats:
                raw_shap[raw_feat] += share

        contribs = []
        for raw_feat in RAW_FEATURES_FOR_QUESTION:
            value = None
            if raw_input is not None:
                value = raw_input.get(raw_feat)

            raw_shap_value = float(raw_shap.get(raw_feat, 0.0))
            display_shap_value = _approval_shap_for_display(
                raw_feat,
                value,
                raw_shap_value,
            )

            contribs.append(
                {
                    "feature": raw_feat,
                    "shap": float(display_shap_value),
                    "raw_shap": float(raw_shap_value),
                    "value": value,
                    "display_direction_override": (
                        "positive_zero_delinquency"
                        if display_shap_value != raw_shap_value
                        else None
                    ),
                }
            )

        neg_sorted = sorted(
            [
                c
                for c in contribs
                if c["shap"] < 0
            ],
            key=lambda d: abs(d["shap"]),
            reverse=True,
        )[:top_k]

        top_negative_features = [c["feature"] for c in neg_sorted]

        return contribs, top_negative_features

    def predict(self, features: dict, raw_input: dict | None = None):
        """
        Predict risk + trả SHAP đã quy đổi về raw feature.

        features:
            model features sau preprocessor.
        raw_input:
            10 raw fields ban đầu, dùng để trả value cho question_engine.
        """
        X = self._build_X(features)

        lgbm_p = float(self.model.predict_proba(X)[:, 1][0])
        calibrated_p = self._predict_calibrated_probability(X)
        calibration_applied = calibrated_p is not None

        if calibrated_p is None:
            calibrated_p = lgbm_p

        lgbm_score = self._score_from_probability(lgbm_p)
        calibrated_score = self._score_from_probability(calibrated_p)

        shap_contribs, top_negative = self._get_shap_contribs_for_approval(
            X,
            raw_input=raw_input,
            top_k=10,
        )

        return {
            "prob_default": calibrated_p,
            "risk_score": calibrated_score,
            "risk_band": self.risk_band(calibrated_p),
            "lgbm_prob_default": lgbm_p,
            "lgbm_risk_score": lgbm_score,
            "lgbm_risk_band": self.risk_band(lgbm_p),
            "calibrated_prob_default": calibrated_p,
            "calibrated_risk_score": calibrated_score,
            "calibrated_risk_band": self.risk_band(calibrated_p),
            "calibration_delta_prob": calibrated_p - lgbm_p,
            "calibration_delta_score": calibrated_score - lgbm_score,
            "calibration_applied": calibration_applied,
            "shap_contribs": shap_contribs,
            "top_negative_approval": top_negative,
        }
