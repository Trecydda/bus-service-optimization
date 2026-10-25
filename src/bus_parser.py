import argparse
import json
import time
import csv
import os
from datetime import datetime
from playwright.sync_api import sync_playwright

class TransportParser:
    def __init__(self, city_name: str, base_url: str, profile_dir: str = "chrome_profile"):
        self.city_name = city_name
        self.base_url = base_url
        self.profile_dir = profile_dir
        self.vehicles_data = []
        self.snapshot_taken = False # Флаг, чтобы не спамить в консоль
        
        self.snapshot_csv = f"vehicles_snapshot_{city_name}.csv"
        self.forecasts_csv = f"forecasts_{city_name}.csv"
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.snapshot_csv):
            with open(self.snapshot_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['timestamp', 'vid', 'rid', 'rnum', 'gos_num', 'lat', 'lon', 'speed'])
                writer.writeheader()
        if not os.path.exists(self.forecasts_csv):
            with open(self.forecasts_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['timestamp', 'vid', 'rid', 'rnum', 'stop_name', 'forecast_time', 'status', 'raw_debug'])
                writer.writeheader()

    def run(self):
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                self.profile_dir,
                headless=False,
                args=['--disable-blink-features=AutomationControlled']
            )
            page = context.new_page()
            
            def handle_response(response):
                # Ловим только первый успешный снимок, чтобы убрать спам
                if "getVehiclesMarkers.php" in response.url and not self.snapshot_taken:
                    try:
                        data = response.json()
                        anims = data.get("anims", [])
                        if len(anims) > 0:
                            self.vehicles_data = anims
                            self._save_snapshot_to_csv()
                            self.snapshot_taken = True
                            print(f"[✓] Успешный перехват снимка: {len(anims)} объектов.")
                    except Exception:
                        pass # Игнорируем фоновые обновления, которые могут прийти не в JSON

            page.on("response", handle_response)
            
            print(f"[→] Переход на {self.base_url}...")
            page.goto(self.base_url, wait_until="networkidle")
            time.sleep(4) # Ждем первичной загрузки
            
            if not self.snapshot_taken:
                print("[✗] Не удалось перехватить начальные данные. Проверьте интернет или URL.")
                context.close()
                return

            print("[→] Начало сбора прогнозов...")
            self._collect_forecasts(page)

            context.close()
            print(f"[✓] Работа завершена. Данные в {self.snapshot_csv} и {self.forecasts_csv}")

    def run_snapshots(self, n_snapshots: int, interval_s: float):
        """Серия снимков без прогнозов — для поиска депо по ночному отстою (src/snapshot.py)"""
        saved, last_save = 0, 0.0
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                self.profile_dir,
                headless=False,
                args=['--disable-blink-features=AutomationControlled']
            )
            page = context.new_page()

            def handle_response(response):
                nonlocal saved, last_save
                if "getVehiclesMarkers.php" not in response.url or saved >= n_snapshots:
                    return
                if time.time() - last_save < interval_s:
                    return
                try:
                    anims = response.json().get("anims", [])
                except Exception:
                    return
                if anims:
                    self.vehicles_data = anims
                    self._save_snapshot_to_csv()
                    saved, last_save = saved + 1, time.time()
                    print(f"[✓] Снимок {saved}/{n_snapshots}: {len(anims)} объектов.")

            page.on("response", handle_response)
            print(f"[→] Переход на {self.base_url}...")
            page.goto(self.base_url, wait_until="networkidle")
            # Сайт сам опрашивает getVehiclesMarkers.php, ждём нужное число снимков
            while saved < n_snapshots:
                page.wait_for_timeout(1000)
            context.close()
            print(f"[✓] Готово. Снимки в {self.snapshot_csv}")

    def _save_snapshot_to_csv(self):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.snapshot_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'vid', 'rid', 'rnum', 'gos_num', 'lat', 'lon', 'speed'])
            for v in self.vehicles_data:
                writer.writerow({
                    'timestamp': ts, 'vid': v.get("id", ""), 'rid': v.get("rid", ""),
                    'rnum': v.get("rnum", ""), 'gos_num': v.get("gos_num", ""),
                    'lat': v.get("lat", ""), 'lon': v.get("lon", ""), 'speed': v.get("speed", "")
                })

    def _collect_forecasts(self, page):
        targets = [v.get("id") for v in self.vehicles_data if v.get("id")]
        print(f"[→] Найдено {len(targets)} целей (vid) для опроса.")

        debug_count = 0 # Счетчик для вывода сырых ошибок
        
        for target in targets:
            time.sleep(1.0) # Уменьшили задержку, так как 2.5с слишком долго для отладки
            
            url = f"php/getVehicleForecasts.php?vid={target}&type=0&city=cheboksary&info=12345&lang=ru&_{int(time.time()*1000)}"

            fetch_script = f"""
                async () => {{
                    try {{
                        const response = await fetch("{url}", {{
                            method: 'GET',
                            credentials: 'include',
                            headers: {{ 'Accept': 'application/json, text/plain, */*' }}
                        }});
                        return await response.text(); // Возвращаем текст, а не сразу JSON
                    }} catch (e) {{
                        return "ERROR: " + e.message;
                    }}
                }}
            """
            
            try:
                raw_text = page.evaluate(fetch_script)
                
                # Проверка на пустоту или служебные слова
                if not raw_text or raw_text.strip() in ["", "EMPTY", "null", "0"]:
                    if debug_count < 3:
                        print(f"[⚠] DEBUG #{debug_count+1}: vid={target} вернул: '{raw_text}'")
                        debug_count += 1
                    continue # Пропускаем молча
                
                # Если пришло что-то похожее на JSON, пробуем распарсить
                try:
                    result = json.loads(raw_text)
                    self._parse_and_save_forecast(target, "vid", result)
                    print(f"[✓] Прогноз для vid={target} получен.")
                except json.JSONDecodeError:
                    if debug_count < 3:
                        print(f"[⚠] DEBUG #{debug_count+1}: vid={target} вернул не JSON: '{raw_text[:100]}...'")
                        debug_count += 1
                        
            except Exception as e:
                print(f"[✗] Критическая ошибка evaluate для vid={target}: {e}")

    def _parse_and_save_forecast(self, target, target_key, data):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rnum = next((v.get("rnum", "") for v in self.vehicles_data if v.get("id") == target), "")
        
        with open(self.forecasts_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'vid', 'rid', 'rnum', 'stop_name', 'forecast_time', 'status', 'raw_debug'])
            
            stations = data.get("stations", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            
            for station in stations:
                writer.writerow({
                    'timestamp': ts, 'vid': target, 'rid': "", 'rnum': rnum,
                    'stop_name': station.get("name", "Unknown"),
                    'forecast_time': str(station.get("forecast") or station.get("time") or station.get("min", "")),
                    'status': station.get("status", "OK"),
                    'raw_debug': ""
                })

if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Сбор данных с buscheb.ru")
    args.add_argument("--night", action="store_true",
                      help="только серия снимков машин (запускать ночью, 0:00–5:00)")
    args.add_argument("--snapshots", type=int, default=10, help="число снимков в режиме --night")
    args.add_argument("--interval", type=float, default=60, help="пауза между снимками, с")
    opts = args.parse_args()

    if opts.night:
        parser = TransportParser(city_name="cheboksary_night", base_url="https://buscheb.ru/")
        parser.run_snapshots(opts.snapshots, opts.interval)
    else:
        parser = TransportParser(city_name="cheboksary", base_url="https://buscheb.ru/")
        parser.run()