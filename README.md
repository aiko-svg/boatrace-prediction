# 🚤 ボートレース予測システム

LightGBM/XGBoostによる機械学習ベースのボートレース1着予測・3連単ボックス予測システム。

## 機能

- **データ収集**: [BOAT RACE公式サイト](https://www.boatrace.jp)からレースデータをスクレイピング
  - 選手成績（勝率・2連率・3連率）
  - スタートタイミング（ST）
  - モーター・ボート番号
  - 天候・水面情報
- **特徴量エンジニアリング**:
  - コース有利度（イン勝率の統計ベースライン）
  - 選手実力スコア（全国成績・当地成績）
  - 選手間の比較指標
  - 会場特性（24場のイン勝率補正）
  - 交互作用特徴量
- **予測モデル**: LightGBM / XGBoost 多クラス分類
  - 5-Fold StratifiedKFold 交差検証
  - 1着コース予測
  - 3連単ボックス予測（上位3艇の全順列）
- **評価**: 的中率・ROI（回収率）計算

## セットアップ

```bash
git clone https://github.com/aiko-ax/boatrace-prediction.git
cd boatrace-prediction
make setup
```

## 使い方

### 1. データ収集

```bash
# 2026年1月のレースデータを収集
make scrape START=20260101 END=20260131
```

⚠️ サーバー負荷軽減のため、リクエスト間に1.5秒のインターバルがあります。
1ヶ月分の全場データ収集には数時間かかります。

### 2. モデル学習

```bash
make train DATA_FILE=data/races_20260101_20260131.csv
```

出力:
- 5-Fold交差検証の精度
- 特徴量重要度Top15
- ROI（参考値）
- 学習済みモデル（`models/boatrace_lightgbm.pkl`）

### 3. レース予測

```bash
# 住之江(12)の今日のレースを予測
make predict JYO=12

# 日付指定
make predict JYO=12 DATE=20260220
```

### Pythonから直接実行

```python
from src.scraper import BoatRaceScraper
from src.features import FeatureEngineer
from src.model import BoatRaceModel

# データ収集
scraper = BoatRaceScraper()
df = scraper.scrape_date_range("20260101", "20260131")

# 特徴量生成 & 学習
fe = FeatureEngineer()
X, y = fe.prepare_train_data(df)

model = BoatRaceModel(model_type="lightgbm")
result = model.train(X, y)
model.save()

# 予測
proba = model.predict_proba(X)  # 各コース1着確率
winner = model.predict_winner(X)  # 1着予測
trifecta = model.predict_trifecta_box(X, top_n=3)  # 3連単BOX
```

## プロジェクト構成

```
boatrace-prediction/
├── src/
│   ├── scraper.py    # データ収集（公式サイトスクレイピング）
│   ├── features.py   # 特徴量エンジニアリング
│   ├── model.py      # 学習・予測モデル
│   └── predict.py    # メイン実行スクリプト
├── data/             # 収集データ（CSV）
├── models/           # 学習済みモデル
├── requirements.txt
├── Makefile
└── README.md
```

## レース場コード

| コード | 場名 | コード | 場名 | コード | 場名 |
|--------|------|--------|------|--------|------|
| 01 | 桐生 | 09 | 津 | 17 | 宮島 |
| 02 | 戸田 | 10 | 三国 | 18 | 徳山 |
| 03 | 江戸川 | 11 | びわこ | 19 | 下関 |
| 04 | 平和島 | 12 | 住之江 | 20 | 若松 |
| 05 | 多摩川 | 13 | 尼崎 | 21 | 芦屋 |
| 06 | 浜名湖 | 14 | 鳴門 | 22 | 福岡 |
| 07 | 蒲郡 | 15 | 丸亀 | 23 | 唐津 |
| 08 | 常滑 | 16 | 児島 | 24 | 大村 |

## 注意事項

- 本システムは研究・学習目的です。ギャンブルへの投資を推奨するものではありません。
- スクレイピングは公式サイトに負荷をかけないよう適切なインターバルを設定しています。
- 予測精度は過去データの質と量に依存します。

## ライセンス

MIT
