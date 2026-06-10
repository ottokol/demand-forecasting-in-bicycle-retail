"""Forecasting framework used in the thesis experiments.

The implementation evaluates seasonal baseline models, Prophet, XGBoost, and
a hybrid Prophet-XGBoost model with rolling-origin cross-validation. The input
dataframe is expected to contain weekly observations with ``ds`` as the date
column and ``y`` as the target variable.
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import Any, Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from scipy.stats import randint, uniform
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor, plot_importance


RANDOM_STATE = 42
WEEKLY_FREQUENCY = "W"
LAG_WEEKS = (52, 104)
PROPHET_SEARCH_ITERATIONS = 50
XGB_SEARCH_ITERATIONS = 50
BASE_MODEL = "base"
HYBRID_MODEL = "hybrid"


BASE_XGB_FEATURE_POOL = [
    "lag_52w",
    "lag_104w",
    "month",
    "weekofyear",
    "quarter",
    "timestep",
]

HYBRID_XGB_FEATURE_POOL = [
    "yhat",
    "lag_52w",
    "lag_104w",
    "month",
    "weekofyear",
    "quarter",
    "timestep",
]


class Forecasting:
    """Run model selection, cross-validation scoring, and final forecasting."""

    def __init__(self, df: pd.DataFrame, forecast_horizon: int = 52) -> None:
        self.df = df
        self.forecast_horizon = forecast_horizon
        self.df_len = len(df)

        self.prophet_params: dict[str, Any] = {}

        self.base_xgb_features: list[str] = []
        self.hybrid_xgb_features: list[str] = []

        self.base_xgb_parameters: dict[str, Any] = {}
        self.hybrid_xgb_parameters: dict[str, Any] = {}

        self.future_forecast_df = pd.DataFrame

        self.prophet_parameters_time = 0
        self.xgb_features_time = 0
        self.xgb_parameters_time = 0

        self.cv_rounds = self.calculate_cv_rounds()
        self.cv_df_dict = self.split_df_for_cv()
        self.find_prophet_parameters()

    def calculate_cv_rounds(self) -> int:
        """Calculate the number of rolling-origin validation rounds."""
        remainder = self.df_len - self.forecast_horizon * 2
        cv_rounds = 0

        while remainder >= self.forecast_horizon:
            cv_rounds += 1
            remainder -= self.forecast_horizon

        return cv_rounds

    def split_df_for_cv(self) -> dict[int | str, pd.DataFrame | dict[str, float]]:
        """Create expanding-window datasets for cross-validation."""
        df_dict: dict[int | str, pd.DataFrame | dict[str, float]] = {}
        remainder = self.df_len - self.forecast_horizon * self.cv_rounds

        for i in range(1, self.cv_rounds + 1):
            df_dict[i] = self.df.iloc[: remainder + i * self.forecast_horizon].copy()

        return df_dict

    def train_val_split(self, df_to_split: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split a dataframe into training history and validation horizon."""
        train = df_to_split[: -self.forecast_horizon].copy()
        val = df_to_split[-self.forecast_horizon :].copy()

        return train, val

    def find_prophet_parameters(self) -> None:
        """Select Prophet hyperparameters by mean CV validation MAE."""
        start = time.perf_counter()
        scores = []

        param_list = list(
            ParameterSampler(
                self._prophet_parameter_distributions(),
                n_iter=PROPHET_SEARCH_ITERATIONS,
                random_state=RANDOM_STATE,
            )
        )

        for i in range(1, self.cv_rounds + 1):
            df = self._cv_df(i).copy()
            df_cut = df.head(len(df) - self.forecast_horizon).copy()

            for params in param_list:
                model = Prophet(**params)
                model.fit(df_cut)
                future = model.make_future_dataframe(
                    periods=self.forecast_horizon,
                    freq=WEEKLY_FREQUENCY,
                )
                forecast = model.predict(future)
                df["yhat"] = forecast["yhat"]

                score = mean_absolute_error(
                    df["y"].tail(self.forecast_horizon),
                    df["yhat"].tail(self.forecast_horizon),
                )
                scores.append({"params": params, "mae": score})

        results_df = pd.DataFrame(scores)
        results_df["params_str"] = results_df["params"].astype(str)

        cv_avg_results = (
            results_df.groupby("params_str")
            .agg({"mae": "mean", "params": "first"})
            .reset_index()
        )

        best_result = cv_avg_results.loc[cv_avg_results["mae"].idxmin()]
        best_params = best_result["params"]

        self.prophet_params = best_params
        self.prophet_parameters_time = time.perf_counter() - start

        self.fit_prophet(best_params)

    def fit_prophet(self, params: dict[str, Any]) -> None:
        """Fit Prophet on each CV training window and store validation forecasts."""
        for i in range(1, self.cv_rounds + 1):
            model = Prophet(**params)

            this_round_df = self._cv_df(i)
            this_round_train, _ = self.train_val_split(this_round_df)

            model.fit(this_round_train)

            future = model.make_future_dataframe(
                periods=self.forecast_horizon,
                freq=WEEKLY_FREQUENCY,
            )
            forecast = model.predict(future)
            this_round_df["yhat"] = forecast[["yhat"]]

            self.cv_df_dict[i] = this_round_df

        self.create_features()

    def create_features(self, df: pd.DataFrame | None = None) -> pd.DataFrame | None:
        """Add lag, calendar, and timestep features.

        If no dataframe is supplied, the features are added to all CV folds. If
        a dataframe is supplied, the feature-augmented dataframe is returned.
        """
        if df is None:
            for i in range(1, self.cv_rounds + 1):
                fold_df = self._add_features(self._cv_df(i).copy())
                self.cv_df_dict[i] = fold_df

            self.fit_baselines()
            return None

        return self._add_features(df)

    def fit_baselines(self, df: pd.DataFrame | None = None) -> pd.DataFrame | None:
        """Fit seasonal naive and single-season mean baseline forecasts."""
        if df is None:
            for i in range(1, self.cv_rounds + 1):
                fold_df = self._fit_baselines_to_frame(self._cv_df(i))
                self.cv_df_dict[i] = fold_df

            self.find_xgb_features()
            return None

        return self._fit_baselines_to_frame(df.copy())

    def find_xgb_features(self) -> None:
        """Select XGBoost feature subsets by exhaustive CV search."""
        start = time.perf_counter()

        self.base_xgb_features = self._run_xgb_feature_search(BASE_XGB_FEATURE_POOL)
        self.hybrid_xgb_features = self._run_xgb_feature_search(HYBRID_XGB_FEATURE_POOL)

        self.xgb_features_time = time.perf_counter() - start

        self.find_xgb_parameters(self.base_xgb_features, model_label=BASE_MODEL)
        self.find_xgb_parameters(self.hybrid_xgb_features, model_label=HYBRID_MODEL)

        self.score_models()

    def find_xgb_parameters(
        self,
        features: list[str],
        model_label: Literal["base", "hybrid"],
    ) -> None:
        """Select XGBoost hyperparameters by mean CV validation MAE."""
        start = time.perf_counter()

        sampler = ParameterSampler(
            self._xgb_parameter_distributions(),
            n_iter=XGB_SEARCH_ITERATIONS,
            random_state=RANDOM_STATE,
        )

        best_score = np.inf
        best_params = None

        for params in sampler:
            scores = []

            for i in range(1, self.cv_rounds + 1):
                df = self._cv_df(i).copy()
                train, test = self.train_val_split(df)

                X_train = train[features]
                y_train = train["y"]
                X_test = test[features]
                y_test = test["y"]

                model = XGBRegressor(**params, random_state=RANDOM_STATE)
                model.fit(X_train, y_train)

                preds = model.predict(X_test)
                score = mean_absolute_error(y_test, preds)
                scores.append(score)

            avg_score = np.mean(scores)

            if avg_score < best_score:
                best_score = avg_score
                best_params = params

        if model_label == BASE_MODEL:
            self.base_xgb_parameters = best_params
        else:
            self.hybrid_xgb_parameters = best_params

        self.xgb_parameters_time = time.perf_counter() - start
        self.fit_xgb(features, best_params, model_label)

    def fit_xgb(
        self,
        features: list[str],
        hyperparameters: dict[str, Any],
        model_label: Literal["base", "hybrid"],
    ) -> None:
        """Fit XGBoost on each CV training window and store validation forecasts."""
        pred_col = "xgb_base_preds" if model_label == BASE_MODEL else "xgb_hybrid_preds"

        for i in range(1, self.cv_rounds + 1):
            df = self._cv_df(i).copy()
            train, test = self.train_val_split(df)

            X_train = train[features]
            y_train = train["y"]
            X_test = test[features]

            model = XGBRegressor(**hyperparameters, random_state=RANDOM_STATE)
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            forecast_indices = df.index[-self.forecast_horizon :]
            df.loc[forecast_indices, pred_col] = preds

            self.cv_df_dict[i] = df

    def score_models(self) -> None:
        """Compute MAE, RMSE, and forecast bias for each CV validation fold."""
        for i in range(1, self.cv_rounds + 1):
            df = self._cv_df(i)
            df_cut = df.tail(self.forecast_horizon).copy()
            y_true = df_cut["y"]

            scores = {}
            scores.update(
                self._compute_metrics("seasonal_naive", y_true, df_cut["seasonal_naive"])
            )
            scores.update(
                self._compute_metrics(
                    "single_season_average",
                    y_true,
                    df_cut["single_season_average"],
                )
            )
            scores.update(self._compute_metrics("prophet", y_true, df_cut["yhat"]))
            scores.update(
                self._compute_metrics("xgb_base", y_true, df_cut["xgb_base_preds"])
            )

            if "xgb_hybrid_preds" in df_cut.columns:
                scores.update(
                    self._compute_metrics(
                        "xgb_hybrid",
                        y_true,
                        df_cut["xgb_hybrid_preds"],
                    )
                )

            self.cv_df_dict[f"{i}scores"] = scores

        self.forecast_future()

    def forecast_future(self) -> None:
        """Train final models on all observations and store future forecasts."""
        df = self.df.copy()
        df["ds"] = pd.to_datetime(df["ds"])

        prophet_model = Prophet(**self.prophet_params)
        prophet_model.fit(df)

        future = prophet_model.make_future_dataframe(
            periods=self.forecast_horizon,
            freq=WEEKLY_FREQUENCY,
        )
        future.loc[future.index[-self.forecast_horizon :], "ds"] += pd.DateOffset(days=4)

        forecast = prophet_model.predict(future)
        forecast = forecast.merge(df[["ds", "y"]], on="ds", how="left")
        forecast = forecast[["ds", "y", "yhat"]]

        forecast = self.create_features(forecast)

        train, test = self.train_val_split(forecast)
        y_train = train["y"]

        xgb_base_model = XGBRegressor(
            random_state=RANDOM_STATE,
            **self.base_xgb_parameters,
        )
        xgb_base_model.fit(train[self.base_xgb_features], y_train)
        preds_base = xgb_base_model.predict(test[self.base_xgb_features])

        xgb_hybrid_model = XGBRegressor(
            random_state=RANDOM_STATE,
            **self.hybrid_xgb_parameters,
        )
        xgb_hybrid_model.fit(train[self.hybrid_xgb_features], y_train)
        preds_hybrid = xgb_hybrid_model.predict(test[self.hybrid_xgb_features])

        fig, ax = plt.subplots(figsize=(10, 6))
        plot_importance(xgb_base_model, ax=ax, title="Feature Importance: Base XGBoost")
        plt.show()

        fig, ax = plt.subplots(figsize=(10, 6))
        plot_importance(
            xgb_hybrid_model,
            ax=ax,
            title="Feature Importance: Hybrid XGBoost (Prophet + XGB)",
        )
        plt.show()

        forecast["xgb_base_preds"] = np.nan
        forecast.loc[forecast.index[-self.forecast_horizon :], "xgb_base_preds"] = (
            preds_base
        )

        forecast["xgb_hybrid_preds"] = np.nan
        forecast.loc[forecast.index[-self.forecast_horizon :], "xgb_hybrid_preds"] = (
            preds_hybrid
        )

        forecast = self.fit_baselines(df=forecast)
        self.future_forecast_df = forecast

    def print_search_times(self) -> None:
        """Print elapsed hyperparameter and feature search times."""
        print(
            "It took "
            f"{round(self.prophet_parameters_time, 4)} seconds to find optimal "
            "Prophet parameters"
        )
        print(
            "It took "
            f"{round(self.xgb_features_time, 4)} seconds to find optimal "
            "XGBoost features"
        )
        print(
            "It took "
            f"{round(self.xgb_parameters_time, 4)} seconds to find optimal "
            "XGBoost parameters"
        )

    def _cv_df(self, round_number: int) -> pd.DataFrame:
        return self.cv_df_dict[round_number]  # type: ignore[return-value]

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for lag in LAG_WEEKS:
            df[f"lag_{lag}w"] = df["y"].shift(lag)

        dates = pd.to_datetime(df["ds"])
        df["month"] = dates.dt.month
        df["weekofyear"] = dates.dt.isocalendar().week.astype(int)
        df["quarter"] = dates.dt.quarter
        df["timestep"] = df.index + 1

        return df

    def _fit_baselines_to_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        df_cut = df.iloc[: -self.forecast_horizon]

        seasonal_naive = df_cut["y"].iloc[-self.forecast_horizon :].values
        df.loc[df.index[-self.forecast_horizon :], "seasonal_naive"] = seasonal_naive

        single_season_average = df_cut["y"].iloc[-self.forecast_horizon :].mean()
        df.loc[df.index[-self.forecast_horizon :], "single_season_average"] = (
            single_season_average
        )

        return df

    def _run_xgb_feature_search(self, feature_list: Iterable[str]) -> list[str]:
        scores = []
        feature_combinations = []

        feature_list = list(feature_list)
        for r in range(1, len(feature_list) + 1):
            for combo in combinations(feature_list, r):
                feature_combinations.append(list(combo))

        for i in range(1, self.cv_rounds + 1):
            df = self._cv_df(i).copy()
            train, test = self.train_val_split(df)
            y_train, y_test = train["y"], test["y"]

            for combo in feature_combinations:
                model = XGBRegressor(random_state=RANDOM_STATE)
                model.fit(train[combo], y_train)
                preds = model.predict(test[combo])

                scores.append(
                    {
                        "features": combo,
                        "features_str": "+".join(combo),
                        "mae": mean_absolute_error(y_test, preds),
                    }
                )

        results_df = pd.DataFrame(scores)
        cv_avg = (
            results_df.groupby("features_str")
            .agg({"mae": "mean", "features": "first"})
            .reset_index()
        )
        return list(cv_avg.loc[cv_avg["mae"].idxmin(), "features"])

    @staticmethod
    def _compute_metrics(
        name: str,
        y_true: pd.Series,
        y_pred: pd.Series,
    ) -> dict[str, float]:
        return {
            f"{name}_mae": round(mean_absolute_error(y_true, y_pred), 3),
            f"{name}_rmse": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
            f"{name}_bias": round(np.mean(y_pred - y_true), 3),
        }

    @staticmethod
    def _prophet_parameter_distributions() -> dict[str, list[Any]]:
        return {
            "seasonality_mode": ["additive", "multiplicative"],
            "growth": ["linear", "flat"],
            "yearly_seasonality": [True, 1, 2, 3],
            "changepoint_prior_scale": [0.001, 0.01, 0.1, 0.5],
            "seasonality_prior_scale": [0.01, 1.0, 10.0],
        }

    @staticmethod
    def _xgb_parameter_distributions() -> dict[str, Any]:
        return {
            "objective": ["reg:squarederror", "reg:absoluteerror"],
            "n_estimators": randint(50, 250),
            "max_depth": randint(2, 5),
            "learning_rate": uniform(0.01, 0.09),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "gamma": uniform(0, 0.3),
            "min_child_weight": randint(1, 6),
            "reg_alpha": uniform(0, 0.5),
            "reg_lambda": uniform(1, 1.5),
        }
