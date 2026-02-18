"""
ボートレース公式サイトからレースデータを収集するスクレイパー
https://www.boatrace.jp からデータを取得
"""

import re
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ボートレース場コード（01〜24）
JYOCODE_MAP = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島",
    "05": "多摩川", "06": "浜名湖", "07": "蒲郡", "08": "常滑",
    "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島",
    "17": "宮島", "18": "徳山", "19": "下関", "20": "若松",
    "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村",
}

BASE_URL = "https://www.boatrace.jp"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

# リクエスト間隔（秒）— サーバー負荷軽減
REQUEST_INTERVAL = 1.5


class BoatRaceScraper:
    """ボートレース公式サイトスクレイパー"""

    def __init__(self, data_dir: str = "data"):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _get(self, url: str) -> Optional[BeautifulSoup]:
        """GETリクエストを送信してBeautifulSoupオブジェクトを返す"""
        try:
            time.sleep(REQUEST_INTERVAL)
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding
            return BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            logger.warning(f"リクエスト失敗: {url} - {e}")
            return None

    def get_race_index(self, date: str) -> list[dict]:
        """
        指定日の開催レース一覧を取得
        date: YYYYMMDD形式
        戻り値: [{"jyo_code": "01", "jyo_name": "桐生", "race_count": 12}, ...]
        """
        url = f"{BASE_URL}/owpc/pc/race/index?hd={date}"
        soup = self._get(url)
        if not soup:
            return []

        results = []
        # 開催場のリンクを探す
        table = soup.select("div.table1 table")
        if not table:
            # 代替: 開催場リストのセクションを探す
            links = soup.select("a[href*='raceindex']")
            for link in links:
                href = link.get("href", "")
                match = re.search(r"jcd=(\d{2})", href)
                if match:
                    jyo_code = match.group(1)
                    results.append({
                        "jyo_code": jyo_code,
                        "jyo_name": JYOCODE_MAP.get(jyo_code, "不明"),
                        "date": date,
                    })
        return results

    def get_race_program(self, date: str, jyo_code: str, race_no: int) -> dict:
        """
        レース番組表（出走表）を取得
        戻り値: レース情報と出場選手データの辞書
        """
        url = (f"{BASE_URL}/owpc/pc/race/racelist"
               f"?rno={race_no}&jcd={jyo_code}&hd={date}")
        soup = self._get(url)
        if not soup:
            return {}

        race_info = {
            "date": date,
            "jyo_code": jyo_code,
            "jyo_name": JYOCODE_MAP.get(jyo_code, "不明"),
            "race_no": race_no,
            "players": [],
        }

        # レースタイトル
        title_el = soup.select_one("h2.heading2_titleName")
        if title_el:
            race_info["race_title"] = title_el.get_text(strip=True)

        # 水面・天候情報（直前情報ページから取得する場合もある）
        weather_el = soup.select_one("div.weather1")
        if weather_el:
            race_info["weather"] = self._parse_weather(weather_el)

        # 出走表テーブル
        rows = soup.select("table.is-w748 tbody")
        if not rows:
            rows = soup.select("div.table1 table tbody")

        for i, row in enumerate(rows[:6], start=1):
            player = self._parse_player_row(row, course=i)
            if player:
                race_info["players"].append(player)

        return race_info

    def _parse_player_row(self, tbody, course: int) -> Optional[dict]:
        """出走表の1行（1選手分）をパース"""
        cells = tbody.select("td")
        if len(cells) < 3:
            return None

        player = {"course": course}

        # 選手登録番号・名前
        name_el = tbody.select_one("a[href*='toban']")
        if name_el:
            href = name_el.get("href", "")
            match = re.search(r"toban=(\d+)", href)
            if match:
                player["toban"] = match.group(1)
            player["name"] = name_el.get_text(strip=True)

        # 各種成績を取得
        texts = [td.get_text(strip=True) for td in cells]
        # テーブル構造に依存するため、数値をできるだけ拾う
        numbers = []
        for t in texts:
            try:
                numbers.append(float(t))
            except ValueError:
                continue

        # 勝率・2連率・3連率（通常は全国成績と当地成績がある）
        if len(numbers) >= 6:
            player["win_rate_all"] = numbers[0] if numbers[0] < 10 else None
            player["rentai2_all"] = numbers[1] if numbers[1] <= 100 else None
            player["rentai3_all"] = numbers[2] if numbers[2] <= 100 else None
            player["win_rate_local"] = numbers[3] if numbers[3] < 10 else None
            player["rentai2_local"] = numbers[4] if numbers[4] <= 100 else None
            player["rentai3_local"] = numbers[5] if numbers[5] <= 100 else None

        # モーター・ボート番号と成績
        motor_el = tbody.select_one("td.is-lineH2")
        if motor_el:
            motor_text = motor_el.get_text(strip=True)
            match = re.match(r"(\d+)", motor_text)
            if match:
                player["motor_no"] = int(match.group(1))

        return player

    def _parse_weather(self, weather_el) -> dict:
        """天候情報をパース"""
        weather = {}
        items = weather_el.select("div.weather1_body span")
        for item in items:
            text = item.get_text(strip=True)
            if "℃" in text:
                weather["temperature"] = text
            elif "m" in text.lower():
                weather["wind_speed"] = text
            elif "cm" in text:
                weather["wave_height"] = text
        # 天候アイコンのalt属性
        img = weather_el.select_one("img")
        if img:
            weather["condition"] = img.get("alt", "不明")
        return weather

    def get_race_result(self, date: str, jyo_code: str, race_no: int) -> dict:
        """
        レース結果を取得
        """
        url = (f"{BASE_URL}/owpc/pc/race/raceresult"
               f"?rno={race_no}&jcd={jyo_code}&hd={date}")
        soup = self._get(url)
        if not soup:
            return {}

        result = {
            "date": date,
            "jyo_code": jyo_code,
            "race_no": race_no,
            "finish_order": [],
            "payoff": {},
            "start_timing": [],
        }

        # 着順テーブル
        rows = soup.select("div.table1 table tbody tr")
        for row in rows:
            cells = row.select("td")
            if len(cells) >= 3:
                entry = {}
                texts = [c.get_text(strip=True) for c in cells]
                if texts[0].isdigit():
                    entry["rank"] = int(texts[0])
                    entry["course"] = int(texts[1]) if texts[1].isdigit() else None
                    # 登録番号
                    name_link = row.select_one("a[href*='toban']")
                    if name_link:
                        entry["name"] = name_link.get_text(strip=True)
                    result["finish_order"].append(entry)

        # スタートタイミング
        st_section = soup.select_one("div.table1_boatImage1")
        if st_section:
            st_items = st_section.select("span")
            for item in st_items:
                text = item.get_text(strip=True)
                # F(フライング)やL(出遅れ)も含む
                result["start_timing"].append(text)

        # 払戻金
        payoff_table = soup.select("div.table1.is-w495 table tbody tr")
        for row in payoff_table:
            cells = row.select("td")
            if len(cells) >= 3:
                bet_type = cells[0].get_text(strip=True)
                combo = cells[1].get_text(strip=True)
                amount = cells[2].get_text(strip=True).replace(",", "").replace("円", "")
                result["payoff"][bet_type] = {
                    "combination": combo,
                    "amount": amount,
                }

        return result

    def get_odds(self, date: str, jyo_code: str, race_no: int) -> dict:
        """3連単オッズを取得"""
        url = (f"{BASE_URL}/owpc/pc/race/odds3t"
               f"?rno={race_no}&jcd={jyo_code}&hd={date}")
        soup = self._get(url)
        if not soup:
            return {}

        odds = {}
        rows = soup.select("table.is-w495 tbody tr")
        for row in rows:
            cells = row.select("td")
            if len(cells) >= 2:
                combo = cells[0].get_text(strip=True)
                val = cells[1].get_text(strip=True)
                odds[combo] = val

        return {"date": date, "jyo_code": jyo_code, "race_no": race_no, "odds_3t": odds}

    def get_beforeinfo(self, date: str, jyo_code: str, race_no: int) -> dict:
        """直前情報（展示タイム・チルト角度・スタート展示）を取得"""
        url = (f"{BASE_URL}/owpc/pc/race/beforeinfo"
               f"?rno={race_no}&jcd={jyo_code}&hd={date}")
        soup = self._get(url)
        if not soup:
            return {}

        info = {
            "date": date, "jyo_code": jyo_code, "race_no": race_no,
            "exhibition": [],
        }

        rows = soup.select("div.table1 table tbody")
        for i, row in enumerate(rows[:6], start=1):
            entry = {"course": i}
            cells = row.select("td")
            texts = [c.get_text(strip=True) for c in cells]
            # 展示タイムは数値
            for t in texts:
                try:
                    val = float(t)
                    if 6.0 < val < 8.0:
                        entry["exhibition_time"] = val
                        break
                except ValueError:
                    continue
            info["exhibition"].append(entry)

        return info

    def scrape_date_range(self, start_date: str, end_date: str,
                          output_prefix: str = "races") -> pd.DataFrame:
        """
        日付範囲でレース結果をまとめて収集し、DataFrameとCSVに保存
        start_date, end_date: YYYYMMDD形式
        """
        start = datetime.strptime(start_date, "%Y%m%d")
        end = datetime.strptime(end_date, "%Y%m%d")
        all_records = []

        current = start
        total_days = (end - start).days + 1
        pbar = tqdm(total=total_days, desc="日付収集中")

        while current <= end:
            date_str = current.strftime("%Y%m%d")
            logger.info(f"収集中: {date_str}")

            # まず開催場を取得
            races = self.get_race_index(date_str)
            if not races:
                # 開催場を取れなかった場合、全場を試す
                for jyo_code in JYOCODE_MAP.keys():
                    for race_no in range(1, 13):
                        record = self._collect_single_race(date_str, jyo_code, race_no)
                        if record:
                            all_records.append(record)
            else:
                for race in races:
                    jyo_code = race["jyo_code"]
                    for race_no in range(1, 13):
                        record = self._collect_single_race(date_str, jyo_code, race_no)
                        if record:
                            all_records.append(record)

            current += timedelta(days=1)
            pbar.update(1)

        pbar.close()

        if not all_records:
            logger.warning("レコードが取得できませんでした")
            return pd.DataFrame()

        df = pd.DataFrame(all_records)
        output_path = self.data_dir / f"{output_prefix}_{start_date}_{end_date}.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"保存完了: {output_path} ({len(df)}件)")
        return df

    def _collect_single_race(self, date: str, jyo_code: str, race_no: int) -> Optional[dict]:
        """1レース分のデータを収集して1行のレコードにまとめる"""
        program = self.get_race_program(date, jyo_code, race_no)
        if not program or not program.get("players"):
            return None

        result = self.get_race_result(date, jyo_code, race_no)
        if not result or not result.get("finish_order"):
            return None

        record = {
            "date": date,
            "jyo_code": jyo_code,
            "jyo_name": JYOCODE_MAP.get(jyo_code, ""),
            "race_no": race_no,
        }

        # 6艇分の選手データをフラットに展開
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

        # 着順
        for entry in result.get("finish_order", []):
            rank = entry.get("rank")
            if rank and 1 <= rank <= 6:
                record[f"rank{rank}_course"] = entry.get("course")

        # 天候
        weather = program.get("weather", {})
        record["weather_condition"] = weather.get("condition", "")
        record["temperature"] = weather.get("temperature", "")
        record["wind_speed"] = weather.get("wind_speed", "")
        record["wave_height"] = weather.get("wave_height", "")

        # 払戻
        payoff = result.get("payoff", {})
        for bet_type, info in payoff.items():
            safe_key = bet_type.replace(" ", "_")
            record[f"payoff_{safe_key}_combo"] = info.get("combination", "")
            record[f"payoff_{safe_key}_amount"] = info.get("amount", "")

        return record


def main():
    """CLIからデータ収集を実行"""
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="ボートレースデータ収集")
    parser.add_argument("--start", required=True, help="開始日 (YYYYMMDD)")
    parser.add_argument("--end", required=True, help="終了日 (YYYYMMDD)")
    parser.add_argument("--output-dir", default="data", help="出力ディレクトリ")
    args = parser.parse_args()

    scraper = BoatRaceScraper(data_dir=args.output_dir)
    df = scraper.scrape_date_range(args.start, args.end)
    print(f"取得件数: {len(df)}")


if __name__ == "__main__":
    main()
