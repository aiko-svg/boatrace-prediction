.PHONY: setup scrape train predict clean

# Python仮想環境パス
VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

# デフォルト設定
MODEL_TYPE := lightgbm
DATA_DIR := data
MODEL_DIR := models

## 環境構築
setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	mkdir -p $(DATA_DIR) $(MODEL_DIR)
	@echo "✅ セットアップ完了"

## データ収集（例: 直近30日）
scrape:
	$(PYTHON) -m src.predict scrape \
		--start $(START) --end $(END) \
		--data-dir $(DATA_DIR)

## モデル学習
train:
	$(PYTHON) -m src.predict train \
		--data-file $(DATA_FILE) \
		--model-type $(MODEL_TYPE) \
		--model-dir $(MODEL_DIR)

## レース予測
predict:
	$(PYTHON) -m src.predict predict \
		--jyo-code $(JYO) \
		--model-type $(MODEL_TYPE) \
		--model-dir $(MODEL_DIR) \
		--data-dir $(DATA_DIR)

## クリーンアップ
clean:
	rm -rf $(VENV) $(MODEL_DIR)/*.pkl __pycache__ src/__pycache__
	@echo "🧹 クリーンアップ完了"

## ヘルプ
help:
	@echo "使い方:"
	@echo "  make setup                          # 環境構築"
	@echo "  make scrape START=20260101 END=20260131  # データ収集"
	@echo "  make train DATA_FILE=data/races.csv      # モデル学習"
	@echo "  make predict JYO=12                      # 予測（住之江）"
	@echo "  make clean                               # クリーンアップ"
