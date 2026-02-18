"""
ボートレース予測モデル
LightGBM / XGBoost を使った多クラス分類（1着予測）と3連単予測
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, log_loss
import lightgbm as lgb
import xgboost as xgb

logger = logging.getLogger(__name__)


class BoatRaceModel:
    """ボートレース予測モデル"""

    def __init__(self, model_type: str = "lightgbm", model_dir: str = "models"):
        """
        model_type: "lightgbm" or "xgboost"
        """
        self.model_type = model_type
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.feature_columns: list[str] = []

    def _get_params(self) -> dict:
        """モデルハイパーパラメータ"""
        if self.model_type == "lightgbm":
            return {
                "objective": "multiclass",
                "num_class": 6,
                "metric": "multi_logloss",
                "boosting_type": "gbdt",
                "num_leaves": 63,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "min_child_samples": 20,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
                "verbose": -1,
                "n_jobs": -1,
                "seed": 42,
            }
        else:  # xgboost
            return {
                "objective": "multi:softprob",
                "num_class": 6,
                "eval_metric": "mlogloss",
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
                "min_child_weight": 5,
                "seed": 42,
                "nthread": -1,
                "verbosity": 0,
            }

    def train(self, X: pd.DataFrame, y: pd.Series,
              num_boost_round: int = 500, early_stopping_rounds: int = 50) -> dict:
        """
        モデルの学習
        y: 1〜6のコース番号 → 0〜5にシフトして学習
        戻り値: 評価結果の辞書
        """
        self.feature_columns = list(X.columns)

        # ターゲットを0-indexed化
        y_shifted = y.astype(int) - 1

        # 無効なラベルを除去
        valid_mask = (y_shifted >= 0) & (y_shifted <= 5)
        X = X[valid_mask]
        y_shifted = y_shifted[valid_mask]

        logger.info(f"学習データ: {len(X)}件, 特徴量: {len(self.feature_columns)}個")

        if self.model_type == "lightgbm":
            return self._train_lightgbm(X, y_shifted, num_boost_round, early_stopping_rounds)
        else:
            return self._train_xgboost(X, y_shifted, num_boost_round, early_stopping_rounds)

    def _train_lightgbm(self, X, y, num_boost_round, early_stopping_rounds) -> dict:
        """LightGBMで学習"""
        params = self._get_params()

        # StratifiedKFoldで交差検証しながら学習
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        best_model = None
        best_score = float("inf")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            dtrain = lgb.Dataset(X_train, label=y_train)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

            callbacks = [
                lgb.early_stopping(stopping_rounds=early_stopping_rounds),
                lgb.log_evaluation(period=100),
            ]

            model = lgb.train(
                params, dtrain,
                num_boost_round=num_boost_round,
                valid_sets=[dval],
                callbacks=callbacks,
            )

            val_pred = model.predict(X_val)
            val_pred_class = np.argmax(val_pred, axis=1)
            acc = accuracy_score(y_val, val_pred_class)
            loss = log_loss(y_val, val_pred, labels=list(range(6)))
            scores.append({"fold": fold, "accuracy": acc, "logloss": loss})
            logger.info(f"Fold {fold}: accuracy={acc:.4f}, logloss={loss:.4f}")

            if loss < best_score:
                best_score = loss
                best_model = model

        self.model = best_model

        avg_acc = np.mean([s["accuracy"] for s in scores])
        avg_loss = np.mean([s["logloss"] for s in scores])
        logger.info(f"平均精度: {avg_acc:.4f}, 平均logloss: {avg_loss:.4f}")

        return {
            "model_type": "lightgbm",
            "cv_scores": scores,
            "avg_accuracy": avg_acc,
            "avg_logloss": avg_loss,
        }

    def _train_xgboost(self, X, y, num_boost_round, early_stopping_rounds) -> dict:
        """XGBoostで学習"""
        params = self._get_params()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        best_model = None
        best_score = float("inf")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            dtrain = xgb.DMatrix(X_train, label=y_train)
            dval = xgb.DMatrix(X_val, label=y_val)

            model = xgb.train(
                params, dtrain,
                num_boost_round=num_boost_round,
                evals=[(dval, "val")],
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=100,
            )

            val_pred = model.predict(dval)
            val_pred_class = np.argmax(val_pred, axis=1)
            acc = accuracy_score(y_val, val_pred_class)
            loss = log_loss(y_val, val_pred, labels=list(range(6)))
            scores.append({"fold": fold, "accuracy": acc, "logloss": loss})
            logger.info(f"Fold {fold}: accuracy={acc:.4f}, logloss={loss:.4f}")

            if loss < best_score:
                best_score = loss
                best_model = model

        self.model = best_model

        avg_acc = np.mean([s["accuracy"] for s in scores])
        avg_loss = np.mean([s["logloss"] for s in scores])
        return {
            "model_type": "xgboost",
            "cv_scores": scores,
            "avg_accuracy": avg_acc,
            "avg_logloss": avg_loss,
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        各コースの1着確率を予測
        戻り値: shape (n_samples, 6) の確率配列（コース1〜6）
        """
        if self.model is None:
            raise RuntimeError("モデルが学習されていません。train()を先に実行してください。")

        X = X[self.feature_columns].fillna(0)

        if self.model_type == "lightgbm":
            return self.model.predict(X)
        else:
            dmat = xgb.DMatrix(X)
            return self.model.predict(dmat)

    def predict_winner(self, X: pd.DataFrame) -> np.ndarray:
        """1着予測（コース番号1〜6）"""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1) + 1  # 0-indexed → 1-indexed

    def predict_trifecta_box(self, X: pd.DataFrame, top_n: int = 3) -> list[list[int]]:
        """
        3連単ボックス予測
        確率上位N艇を選び、その組み合わせを3連単ボックスとして返す
        戻り値: [[コースA, コースB, コースC], ...] のリスト
        """
        from itertools import permutations

        proba = self.predict_proba(X)
        results = []

        for row in proba:
            # 確率上位のコースを取得（0-indexed）
            top_courses = np.argsort(row)[::-1][:top_n] + 1  # 1-indexed
            # 3連単ボックス = 全順列
            box = list(permutations(top_courses, 3))
            results.append({
                "top_courses": top_courses.tolist(),
                "box_combinations": [list(p) for p in box],
                "probabilities": {int(c): float(row[c - 1]) for c in top_courses},
            })

        return results

    def evaluate_roi(self, df: pd.DataFrame, X: pd.DataFrame,
                     bet_amount: int = 100) -> dict:
        """
        ROI（回収率）を計算
        df: 結果データ（payoff情報を含む）
        X: 特徴量
        """
        predictions = self.predict_winner(X)
        total_bet = 0
        total_return = 0
        correct = 0
        total = len(predictions)

        for i, pred_course in enumerate(predictions):
            if i >= len(df):
                break
            row = df.iloc[i]
            actual_winner = row.get("rank1_course")

            total_bet += bet_amount

            if pd.notna(actual_winner) and int(actual_winner) == pred_course:
                correct += 1
                # 単勝払戻金を取得（あれば）
                payoff_col = [c for c in row.index if "payoff" in c and "amount" in c]
                if payoff_col:
                    try:
                        payout = int(str(row[payoff_col[0]]).replace(",", ""))
                        total_return += payout
                    except (ValueError, TypeError):
                        total_return += bet_amount  # 払戻不明の場合

        hit_rate = correct / total if total > 0 else 0
        roi = total_return / total_bet if total_bet > 0 else 0

        result = {
            "total_races": total,
            "correct": correct,
            "hit_rate": hit_rate,
            "total_bet": total_bet,
            "total_return": total_return,
            "roi": roi,
            "profit": total_return - total_bet,
        }

        logger.info(f"的中率: {hit_rate:.2%} ({correct}/{total})")
        logger.info(f"ROI: {roi:.2%} (投資: {total_bet:,}円, 回収: {total_return:,}円)")

        return result

    def save(self, filename: str = "model") -> Path:
        """モデルを保存"""
        if self.model is None:
            raise RuntimeError("保存するモデルがありません")

        model_path = self.model_dir / f"{filename}.pkl"
        data = {
            "model": self.model,
            "model_type": self.model_type,
            "feature_columns": self.feature_columns,
        }
        joblib.dump(data, model_path)
        logger.info(f"モデル保存: {model_path}")
        return model_path

    def load(self, filename: str = "model") -> None:
        """モデルを読み込み"""
        model_path = self.model_dir / f"{filename}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"モデルファイルが見つかりません: {model_path}")

        data = joblib.load(model_path)
        self.model = data["model"]
        self.model_type = data["model_type"]
        self.feature_columns = data["feature_columns"]
        logger.info(f"モデル読み込み: {model_path}")

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """特徴量の重要度を取得"""
        if self.model is None:
            raise RuntimeError("モデルが学習されていません")

        if self.model_type == "lightgbm":
            importance = self.model.feature_importance(importance_type="gain")
            names = self.model.feature_name()
        else:
            importance = list(self.model.get_score(importance_type="gain").values())
            names = list(self.model.get_score(importance_type="gain").keys())

        df_imp = pd.DataFrame({
            "feature": names,
            "importance": importance,
        }).sort_values("importance", ascending=False).head(top_n)

        return df_imp
