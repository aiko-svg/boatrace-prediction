#!/usr/bin/env python3
"""
ボートレース予測メインスクリプト
データ収集 → 特徴量生成 → モデル学習/予測 を統合実行
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

from src.scraper import BoatRaceScraper, JYOCODE_MAP
from src.features import FeatureEngineer
from src.model import BoatRaceModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def cmd_scrape(args):
    """データ収集コマンド"""
    logger.info(f"データ収集開始: {args.start} 〜 {args.end}")
    scraper = BoatRaceScraper(data_dir=args.data_dir)
    df = scraper.scrape_date_range(args.start, args.end)
    logger.info(f"収集完了: {len(df)}件")
    return df


def cmd_train(args):
    """モデル学習コマンド"""
    # データ読み込み
    data_path = Path(args.data_file)
    if not data_path.exists():
        logger.error(f"データファイルが見つかりません: {data_path}")
        sys.exit(1)

    logger.info(f"データ読み込み: {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"データ件数: {len(df)}")

    # 特徴量生成
    fe = FeatureEngineer()
    X, y = fe.prepare_train_data(df)
    logger.info(f"特徴量数: {X.shape[1]}, 学習サンプル数: {X.shape[0]}")

    # モデル学習
    model = BoatRaceModel(model_type=args.model_type, model_dir=args.model_dir)
    result = model.train(X, y)

    print("\n" + "=" * 60)
    print("📊 学習結果")
    print("=" * 60)
    print(f"モデルタイプ: {result['model_type']}")
    print(f"平均精度: {result['avg_accuracy']:.4f}")
    print(f"平均LogLoss: {result['avg_logloss']:.4f}")
    print("\nFold別結果:")
    for s in result["cv_scores"]:
        print(f"  Fold {s['fold']}: accuracy={s['accuracy']:.4f}, logloss={s['logloss']:.4f}")

    # 特徴量重要度
    print("\n📈 特徴量重要度 Top 15:")
    imp = model.feature_importance(top_n=15)
    for _, row in imp.iterrows():
        print(f"  {row['feature']:40s} {row['importance']:.1f}")

    # モデル保存
    model_path = model.save(filename=f"boatrace_{args.model_type}")
    print(f"\n✅ モデル保存: {model_path}")

    # ROI計算（学習データ上での参考値）
    df_feat = fe.build_features(df)
    feat_cols = fe.get_feature_columns(df_feat)
    X_all = df_feat[feat_cols].fillna(0).astype(float)
    roi_result = model.evaluate_roi(df_feat, X_all)

    print("\n💰 ROI（学習データ上、参考値）:")
    print(f"  的中率: {roi_result['hit_rate']:.2%}")
    print(f"  ROI: {roi_result['roi']:.2%}")
    print(f"  損益: {roi_result['profit']:+,}円")


def cmd_predict(args):
    """予測コマンド — 指定日・指定場のレースを予測"""
    date = args.date or datetime.now().strftime("%Y%m%d")
    jyo_code = args.jyo_code

    logger.info(f"予測対象: {date} {JYOCODE_MAP.get(jyo_code, jyo_code)}")

    # スクレイパーで最新データ取得
    scraper = BoatRaceScraper(data_dir=args.data_dir)
    fe = FeatureEngineer()

    # モデル読み込み
    model = BoatRaceModel(model_type=args.model_type, model_dir=args.model_dir)
    model.load(filename=f"boatrace_{args.model_type}")

    print("\n" + "=" * 60)
    print(f"🚤 ボートレース予測 — {date} {JYOCODE_MAP.get(jyo_code, jyo_code)}")
    print("=" * 60)

    for race_no in range(1, 13):
        program = scraper.get_race_program(date, jyo_code, race_no)
        if not program or not program.get("players"):
            continue

        # 1レース分のDataFrameを作成
        record = {
            "date": date,
            "jyo_code": jyo_code,
            "race_no": race_no,
        }
        for p in program.get("players", []):
            c = p.get("course", 0)
            record[f"player{c}_name"] = p.get("name", "")
            record[f"player{c}_toban"] = p.get("toban", "")
            record[f"player{c}_win_rate_all"] = p.get("win_rate_all")
            record[f"player{c}_rentai2_all"] = p.get("rentai2_all")
            record[f"player{c}_rentai3_all"] = p.get("rentai3_all")
            record[f"player{c}_win_rate_local"] = p.get("win_rate_local")
            record[f"player{c}_rentai2_local"] = p.get("rentai2_local")
            record[f"player{c}_rentai3_local"] = p.get("rentai3_local")
            record[f"player{c}_motor_no"] = p.get("motor_no")

        df_race = pd.DataFrame([record])
        df_feat = fe.build_features(df_race)
        feat_cols = fe.get_feature_columns(df_feat)
        X = df_feat[feat_cols].fillna(0).astype(float)

        # 予測
        proba = model.predict_proba(X)[0]
        winner = model.predict_winner(X)[0]
        trifecta = model.predict_trifecta_box(X, top_n=3)[0]

        print(f"\n--- {race_no}R ---")
        # 出走選手
        for c in range(1, 7):
            name = record.get(f"player{c}_name", "???")
            wr = record.get(f"player{c}_win_rate_all", "?")
            prob = proba[c - 1] * 100
            marker = " ◎" if c == winner else ""
            print(f"  {c}コース {name:6s} (勝率:{wr}) → {prob:5.1f}%{marker}")

        print(f"  🏆 1着予測: {winner}コース")
        print(f"  📦 3連単BOX: {trifecta['top_courses']} "
              f"({len(trifecta['box_combinations'])}点)")


def main():
    parser = argparse.ArgumentParser(
        description="🚤 ボートレース予測システム",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  # データ収集（過去30日分）
  python -m src.predict scrape --start 20260101 --end 20260131

  # モデル学習
  python -m src.predict train --data-file data/races_20260101_20260131.csv

  # 本日のレース予測（住之江）
  python -m src.predict predict --jyo-code 12
        """,
    )
    parser.add_argument("--data-dir", default="data", help="データディレクトリ")
    parser.add_argument("--model-dir", default="models", help="モデルディレクトリ")
    parser.add_argument("--model-type", default="lightgbm",
                        choices=["lightgbm", "xgboost"], help="モデルタイプ")

    subparsers = parser.add_subparsers(dest="command", help="サブコマンド")

    # scrape
    p_scrape = subparsers.add_parser("scrape", help="データ収集")
    p_scrape.add_argument("--start", required=True, help="開始日 (YYYYMMDD)")
    p_scrape.add_argument("--end", required=True, help="終了日 (YYYYMMDD)")

    # train
    p_train = subparsers.add_parser("train", help="モデル学習")
    p_train.add_argument("--data-file", required=True, help="学習データCSVファイル")

    # predict
    p_predict = subparsers.add_parser("predict", help="レース予測")
    p_predict.add_argument("--date", help="予測日 (YYYYMMDD, デフォルト: 今日)")
    p_predict.add_argument("--jyo-code", required=True, help="レース場コード (01-24)")

    args = parser.parse_args()

    if args.command == "scrape":
        cmd_scrape(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "predict":
        cmd_predict(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
