"""
特徴量エンジニアリングモジュール
スクレイピングデータから予測に使う特徴量を生成する
"""

import numpy as np
import pandas as pd
from typing import Optional


# コース別の全国平均1着率（統計値、特徴量の基準として使用）
COURSE_WIN_RATE_BASELINE = {
    1: 0.545,  # 1コースはインが圧倒的有利
    2: 0.145,
    3: 0.120,
    4: 0.105,
    5: 0.055,
    6: 0.030,
}

# ボートレース場ごとのイン勝率（特徴量補正用）
JYOCODE_IN_RATE = {
    "01": 0.51, "02": 0.46, "03": 0.44, "04": 0.49,
    "05": 0.52, "06": 0.54, "07": 0.54, "08": 0.56,
    "09": 0.55, "10": 0.51, "11": 0.52, "12": 0.53,
    "13": 0.55, "14": 0.56, "15": 0.58, "16": 0.53,
    "17": 0.57, "18": 0.60, "19": 0.57, "20": 0.53,
    "21": 0.60, "22": 0.50, "23": 0.55, "24": 0.63,
}


class FeatureEngineer:
    """レースデータから特徴量を生成するクラス"""

    def __init__(self):
        pass

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        DataFrameから特徴量を生成
        入力: スクレイパーが出力した生データ
        出力: 特徴量を追加したDataFrame
        """
        df = df.copy()

        # 基本特徴量の生成
        df = self._add_course_features(df)
        df = self._add_player_features(df)
        df = self._add_venue_features(df)
        df = self._add_interaction_features(df)

        # ターゲット変数（1着のコース番号）
        if "rank1_course" in df.columns:
            df["target_winner"] = df["rank1_course"].astype(float)

        return df

    def _add_course_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """コース関連の特徴量"""
        for c in range(1, 7):
            # コース別基準勝率
            df[f"course{c}_baseline_win"] = COURSE_WIN_RATE_BASELINE.get(c, 0.0)

            # 各選手の勝率とコース基準勝率の差分（選手の実力がコースの有利不利を上回るか）
            wr_col = f"player{c}_win_rate_all"
            if wr_col in df.columns:
                baseline = COURSE_WIN_RATE_BASELINE.get(c, 0.0)
                # 勝率をスケール変換（勝率は1.00〜8.00なので正規化）
                df[f"feat_player{c}_wr_norm"] = df[wr_col].astype(float) / 8.0
                df[f"feat_player{c}_wr_advantage"] = (
                    df[wr_col].astype(float) / 8.0 - baseline
                )

            # 2連率・3連率
            for stat in ["rentai2_all", "rentai3_all", "rentai2_local", "rentai3_local"]:
                col = f"player{c}_{stat}"
                if col in df.columns:
                    df[f"feat_player{c}_{stat}_norm"] = df[col].astype(float) / 100.0

        return df

    def _add_player_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """選手間の比較特徴量"""
        # 全選手の勝率を横並びにして比較
        wr_cols = [f"player{c}_win_rate_all" for c in range(1, 7)]
        existing_wr = [c for c in wr_cols if c in df.columns]

        if existing_wr:
            wr_matrix = df[existing_wr].astype(float)

            # 各コースの選手勝率の順位（1=最高）
            ranks = wr_matrix.rank(axis=1, ascending=False, method="min")
            for i, col in enumerate(existing_wr, start=1):
                df[f"feat_player{i}_wr_rank"] = ranks[col]

            # 最高勝率との差分
            max_wr = wr_matrix.max(axis=1)
            for i, col in enumerate(existing_wr, start=1):
                df[f"feat_player{i}_wr_diff_from_top"] = max_wr - wr_matrix[col]

            # 勝率の標準偏差（実力が拮抗しているか）
            df["feat_wr_std"] = wr_matrix.std(axis=1)
            df["feat_wr_mean"] = wr_matrix.mean(axis=1)
            df["feat_wr_max"] = wr_matrix.max(axis=1)
            df["feat_wr_min"] = wr_matrix.min(axis=1)

        # 全国成績と当地成績の差分（当地で強い選手の検出）
        for c in range(1, 7):
            wr_all = f"player{c}_win_rate_all"
            wr_local = f"player{c}_win_rate_local"
            if wr_all in df.columns and wr_local in df.columns:
                df[f"feat_player{c}_local_advantage"] = (
                    df[wr_local].astype(float) - df[wr_all].astype(float)
                )

        return df

    def _add_venue_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """開催場の特徴量"""
        if "jyo_code" in df.columns:
            # 開催場のイン勝率
            df["feat_venue_in_rate"] = df["jyo_code"].map(JYOCODE_IN_RATE).fillna(0.54)

            # 開催場の数値コード（カテゴリカル特徴量）
            df["feat_venue_code"] = df["jyo_code"].astype(int)

        if "race_no" in df.columns:
            # レース番号（後半レースは本命決着が多い傾向）
            df["feat_race_no"] = df["race_no"].astype(int)
            df["feat_is_last3"] = (df["race_no"].astype(int) >= 10).astype(int)

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """交互作用特徴量"""
        # 1コース選手の勝率 × 会場イン勝率
        if "player1_win_rate_all" in df.columns and "feat_venue_in_rate" in df.columns:
            df["feat_in_course_x_venue"] = (
                df["player1_win_rate_all"].astype(float) / 8.0
                * df["feat_venue_in_rate"]
            )

        # 1コースと2コースの勝率差（1コースが逃げやすいか）
        if "player1_win_rate_all" in df.columns and "player2_win_rate_all" in df.columns:
            df["feat_in_vs_2course_diff"] = (
                df["player1_win_rate_all"].astype(float)
                - df["player2_win_rate_all"].astype(float)
            )

        # 各選手のスコア（勝率×コース有利度の加重平均）
        for c in range(1, 7):
            wr_col = f"player{c}_win_rate_all"
            r2_col = f"player{c}_rentai2_all"
            r3_col = f"player{c}_rentai3_all"
            baseline = COURSE_WIN_RATE_BASELINE.get(c, 0.05)

            if wr_col in df.columns:
                wr = df[wr_col].astype(float).fillna(0)
                r2 = df[r2_col].astype(float).fillna(0) if r2_col in df.columns else 0
                r3 = df[r3_col].astype(float).fillna(0) if r3_col in df.columns else 0

                # 総合スコア: 勝率50% + 2連率25% + 3連率25% にコース補正をかける
                score = (wr / 8.0 * 0.5 + r2 / 100.0 * 0.25 + r3 / 100.0 * 0.25) * (1 + baseline)
                df[f"feat_player{c}_composite_score"] = score

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """モデル学習に使用する特徴量カラム一覧を返す"""
        return [c for c in df.columns if c.startswith("feat_")]

    def prepare_train_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        学習用にX, yを分離して返す
        yはワンホット化せず、1着コース番号（1-6）をそのまま返す
        """
        df_feat = self.build_features(df)
        feat_cols = self.get_feature_columns(df_feat)

        if "target_winner" not in df_feat.columns:
            raise ValueError("結果データ(rank1_course)がありません")

        # 欠損値処理
        X = df_feat[feat_cols].fillna(0).astype(float)
        y = df_feat["target_winner"].dropna()

        # y が存在する行のみ
        valid_idx = y.index
        X = X.loc[valid_idx]

        return X, y
