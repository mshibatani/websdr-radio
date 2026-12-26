# internet-radio

インターネットに公開されているアマチュア無線受信機（[KiwiSDR](http://kiwisdr.com/)）の音声を、
**APIで操作できるインターネットラジオ**です。ブラウザで聴くための簡単な画面も付いています。

AIからの操作やモールス解読など、後から作るアプリケーションの土台にすることを目的にしています。

> 受信機は、個人が善意で無料公開しているものです。この基盤は、公開者に迷惑をかけないことを最優先にしています
> （[節度ルール](#節度ルール公開者に迷惑をかけないために)）。

## できること

- 公開受信機の一覧を検索し、接続前に空き具合を確認する
- 受信機に接続して聴き、周波数とモード（USB / LSB / CW / AM / NBFM）を変える
- 音声を WebSocket（16bit PCM）でリアルタイムに受け取る。直近 N 秒の WAV を取ったり、録音したりもできる
- ウォーターフォールを表示する。信号をクリックすると、その周波数に合わせる
- 信号の位置（周波数・強さ・SN比）を API で取る
- Sメーターを針式で表示する。モールスの断続に合わせて振れる
- モールス（CW）を文字にする。欧文と和文に対応
- ボタン1つで、上（下）の次の信号へ移る（オートチューニング）
- 接続できた受信機に ⭐ を付けて覚えておく

## 必要なもの

- Python 3.12 以上
- [uv](https://docs.astral.sh/uv/)

## 起動

```sh
uv sync
uv run python -m internet_radio
```

ブラウザで http://127.0.0.1:8000/ を開きます。

同じ家のネットワークにある別の端末（iPhone など）から使うときは、すべてのアドレスで待ち受けます。

```sh
IR_HOST=0.0.0.0 uv run python -m internet_radio
```

> **認証はありません。** 家のネットワークの中だけで使ってください。インターネットに公開しないでください。

## 設定（環境変数）

| 変数 | 既定値 | 内容 |
|---|---|---|
| `IR_HOST` | `127.0.0.1` | 待ち受けるアドレス |
| `IR_PORT` | `8000` | 待ち受けるポート |
| `IR_IDENT_USER` | （空＝匿名） | 受信機の利用者一覧に出る名前。コールサインなど。英数字と `/_.-` だけ、32文字まで |
| `IR_RECORDINGS_DIR` | `recordings` | 録音の保存先 |
| `IR_DATA_DIR` | `data` | ⭐の記録（`favorites.json`）とログ（`internet-radio.log`）の保存先 |
| `IR_PLUGINS_DIR` | `plugins` | 解析プラグインの置き場所。中の Python をそのまま実行するので、信頼できるものだけを置くこと |
| `IR_DIRECTORY_URL` | `http://rx.linkfanel.net/kiwisdr_com.js` | 公開受信機の一覧の取得元 |

## 画面の使い方

1. **受信機を探す**：キーワード（例: `Japan`）で検索し、一覧の「選ぶ」を押します。⭐の受信機が先頭に並びます。
2. **接続する**：周波数とモードを決めて「接続して聴く」を押します。接続中は経過秒数が出ます。約30秒で諦めます。
3. **受信中**
   - 周波数は、入力欄か ±1 / ±0.1 kHz のボタンで変えます。ウォーターフォールの信号をクリックしても合わせられます。
   - CW モードの周波数は、**信号そのものの周波数**です。KiwiSDR 公式画面と同じで、信号は 500 Hz の音で聞こえます。
   - ウォーターフォールは「広く」「狭く」「中央へ」で表示範囲を変えます。受信機のウォーターフォール枠が埋まっているときは表示せず、理由と使用中の枠の数を出します。
   - 受信機の持ち主が無操作の時間制限を決めている場合は、残り1分で「まだ聴いています」ボタンが出ます。自分で押すと延長されます。

### CW解読

CW モードにすると、ウォーターフォールの下に解読した文字が約2秒遅れで流れます。USB / LSB ではスイッチを入れたときだけ動きます。

- 欧文と和文を自動で見分けます。和文とわかると `〔和文〕` に続けて、直前の部分を読み直します。「文字」の欄でどちらかに決めておくこともできます。
- 一番強い信号を1つだけ読みます。とても弱い信号や、打ち方の揺れが大きい信号は読み違えます。
- 語の区切りは、`CQ` や `TNX` などのよく使う略語も手がかりにして決めます。変えるのは空白だけで、文字を推測で直すことはありません。
- 「ファイルに保存」を入れると `data/cw/日付.txt` に残します。他の人の交信なので、公開しないでください。

### オートチューニング

「▼ 下へ」「上へ ▲」を押すと、今の周波数から見て次の信号へ移ります。モードに合った信号（CW なら狭い信号、USB / LSB なら声）だけに止まります。

- ウォーターフォールが出ているときは、表示されている範囲から探してすぐに移ります。
- 出ていないときは、受信幅を広げて少しずつ聞いて回ります。最長で40秒ほどかかり、その間は探している場所の音が聞こえます。「止める」で元の周波数に戻ります。
- 見つからなければ元の周波数に戻ります。同じボタンをもう一度押すと、その先を探します。

ほかの解析も、`plugins/<名前>/` に置けば起動時に読み込みます。作り方は `docs/specs/plugins-cw.md` にあります。

## 節度ルール（公開者に迷惑をかけないために）

| ルール | 内容 |
|---|---|
| 接続は1本だけ | 別の受信機に接続すると、前の接続は切ります |
| 時間の上限 | 空き具合で決めます。空きが2枠以上なら60分、1枠なら30分、それ以外や不明なら10分。接続中に混んできたら縮め、空いても延ばしません |
| 満室なら接続しない | 接続の直前に受信機に空き状況を問い合わせます |
| 無人なら切る | 聴いている人も録音もなく、API 操作もない状態が2分続いたら切ります |
| 受信機の制限を尊重 | 受信機側の制限（無操作の時間制限・同じIPで24時間あたりの上限）を、自動操作でかわしません。無操作の制限を延ばすのは、人がボタンを押したときだけです |
| 自動で再接続しない | 受信機側から切られても、つなぎ直しません |
| ウォーターフォール枠を占有しない | ウォーターフォールを開いている間だけ枠を使い、閉じたら（タブを裏に回したときも）手放します。枠が埋まっているときは取りに行きません。空いたときの再試行は1分に1回までです |
| 通信は最小限 | 送るのは接続維持に必要な keepalive と、利用者一覧の問い合わせ（5秒ごと）だけです |

受信機から切られたときは、受信機が知らせてきた理由を画面と API で返します。例: 「無操作のため」「同じIPでの利用時間の上限」「管理者による切断」。

## API

FastAPI の自動ドキュメントが http://127.0.0.1:8000/docs にあります。

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/api/receivers?q=&available=&starred=&limit=` | 公開受信機の一覧（⭐付き） |
| GET | `/api/receivers/status?host=&port=` | 受信機ごとの空き状況 |
| GET / PUT / DELETE | `/api/favorites` | ⭐の一覧 / 付ける `{host, port, name?}` / 外す `?host=&port=` |
| POST | `/api/session` | 接続 `{host, port, freq_khz, mode, low_cut?, high_cut?, max_minutes?}` |
| GET | `/api/session` | 状態（周波数、残り時間、Sメーター、受信機の制限など）と、直前の切断理由 |
| PATCH | `/api/session` | 同調 `{freq_khz?, mode?, low_cut?, high_cut?}` |
| DELETE | `/api/session` | 切断 |
| POST | `/api/session/still-listening` | 受信機の無操作の時間制限を延ばす（人の操作から呼ぶこと） |
| WS | `/api/audio` | 音声の配信 |
| GET | `/api/audio/snapshot?seconds=N` | 直近 N 秒（1〜60）の WAV |
| POST | `/api/recordings`、`/api/recordings/stop` | 録音の開始 / 停止 |
| GET | `/api/recordings`、`/api/recordings/{name}` | 録音の一覧 / ダウンロード |
| WS | `/api/waterfall` | ウォーターフォールの配信 |
| GET / PATCH | `/api/waterfall` | 表示の状態 / 変更 `{zoom?, center_khz?, speed?: "1hz"\|"med"\|"fast"}` |
| POST | `/api/waterfall/retry` | ウォーターフォール枠をもう一度取りに行く |
| GET | `/api/waterfall/peaks?min_snr_db=&limit=` | 今の信号の位置 |
| GET | `/api/plugins` | 解析プラグインの一覧と状態 |
| PATCH | `/api/plugins/{name}` | 今のモードでのオン・オフと、ファイルへの保存、プラグインごとの設定 `{enabled?, save?, options?}` |
| POST | `/api/plugins/{name}/buttons/{button}` | プラグインのボタンを押す。オートチューニングは `autotune` の `up` / `down` |
| POST | `/api/scan/stop` | 信号探しを途中で止め、元の周波数に戻す |
| GET | `/api/plugins/{name}/results?since=&limit=` | 解析の直近の結果 |
| WS | `/api/plugins/{name}/events?since=` | 解析の結果をリアルタイムに受け取る |

### 例

```sh
# 日本の空いている受信機を探す
curl 'http://127.0.0.1:8000/api/receivers?q=Japan&available=true'

# 7.074 MHz USB で接続する
curl -X POST http://127.0.0.1:8000/api/session \
  -H 'Content-Type: application/json' \
  -d '{"host": "example.kiwisdr.com", "port": 8073, "freq_khz": 7074, "mode": "usb"}'

# CW で 7.010 MHz に合わせる
curl -X PATCH http://127.0.0.1:8000/api/session \
  -H 'Content-Type: application/json' -d '{"freq_khz": 7010, "mode": "cw"}'

# 直近10秒を WAV で保存する
curl -o last10s.wav 'http://127.0.0.1:8000/api/audio/snapshot?seconds=10'

# 切断する
curl -X DELETE http://127.0.0.1:8000/api/session
```

### `/api/audio` のメッセージ

| 種類 | 内容 |
|---|---|
| 文字 `{"type":"meta","format":"s16le","channels":1,"sample_rate":12000.0}` | 最初に1回届く |
| 文字 `{"type":"s","rssi_dbm":-73.0}` | 直後の音声と同じ時点のSメーター値。約43ミリ秒ごと |
| バイナリ | 音声（16bit 符号付き、リトルエンディアン、モノラル） |
| 文字 `{"type":"end","reason":…,"detail":…}` | 切断されたとき |

### `/api/waterfall` のメッセージ

| 種類 | 内容 |
|---|---|
| 文字 `{"type":"mode","mode":…,"detail":…,"view":…,"slots":…}` | 方式が変わったとき。mode は `pending`（確保中）/ `wide`（表示中）/ `audio`（枠が埋まっていて表示できない） |
| 文字 `{"type":"line","start_khz":…,"span_khz":…,"bins":…}` | 次の行から表示範囲が変わるとき |
| バイナリ | 1行分（1024点、各値は dBm + 255） |

## 構成

```
src/internet_radio/
  __main__.py        起動（ログは data/internet-radio.log にも残す）
  api.py             REST / WebSocket API
  session.py         接続の管理（時間上限・無人切断・ウォーターフォールの枠の確保と手放し）
  policy.py          節度ルール（純粋関数）
  waterfall.py       表示範囲の計算、信号の位置の検出
  audio.py           ADPCM の復号、リングバッファ、WAV
  favorites.py       ⭐の記録
  plugins.py         解析プラグインの読み込みと実行
  config.py          環境変数からの設定
  sources/base.py    受信元の抽象（KiwiSDR 以外を後から足せるように）
  sources/kiwi/      KiwiSDR の接続・プロトコル・公開一覧
  static/index.html  ブラウザの画面
plugins/cw/          CW（モールス）解読プラグイン
plugins/autotune/    オートチューニングプラグイン
tests/               偽の KiwiSDR サーバーを使ったテスト
SPEC.md              仕様（要件番号 R1〜、エッジケース E1〜）
```

## テスト

```sh
uv run pytest
```

テストは、偽の KiwiSDR サーバーと偽の受信元を使います。実際の受信機には接続しません。

## 開発メモ

- 実際の受信機で試すときは、空いている受信機を選び、短時間で切断してください。
- kiwisdr.com のサイトを、プログラムで取得しないでください。公開一覧は、`IR_DIRECTORY_URL` の取得元から読みます。
- KiwiSDR の仕様のうち、実装で気を付けている点:
  - 同じ IP・同じ URL タイムスタンプの SND と W/F を、受信機は一組として扱います。片方を閉じると、もう片方も理由なしに切られます。そのため、タイムスタンプは接続ごとに変えています。
  - CW の周波数は信号の周波数です。受信機には、パスバンド中央の分だけ下げて送ります。

## ライセンス

[MIT License](LICENSE)

KiwiSDR は jks-prv 氏のプロジェクトです。このソフトウェアは KiwiSDR の公式のものではありません。
