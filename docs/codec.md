# 数値配列を学習して圧縮・復元する

**日本語** · [English](codec.en.md) · [検証結果](../benchmarks/README.md) · [Windowsの操作手順](windows-ja.txt)

最後の軸が特徴量の配列を対象にします。たとえば `(32, 64, 128)` なら、128次元のベクトルを2,048件符号化し、同じ形・同じ順で復元します。圧縮には学習済みモデルが必要です。**通常の復元に必要なファイルは `.gcz` だけ**です。

**非可逆圧縮です。** 大切な原本は保持してください。復元した数値をそのまま分類や検索に使う場合、実際のタスクでも精度を確かめてください。高い平均コサイン類似度でも、一部の特徴量の値や検索結果が変わることがあります。

## 導入

ルートで Python 3.12 の仮想環境を有効にし、用途に合う行を1つ実行します。

| 目的 | コマンド |
|---|---|
| 既存の数値モデル `.gcm` で圧縮、または `.gcz` を復元 | `python -m pip install .` |
| 上記に加えて局所 PCA を学習 | `python -m pip install ".[train]"` |
| 全方式の学習、リポジトリの既存 `.pt` の変換・利用 | `python -m pip install ".[cae]"` |

Windows 版を受け取った場合は、展開したフォルダーの `GoodCover.exe` を使えます。Python で同じ画面を開く場合は Tk が入った環境で `python -m goodcover gui` を実行します。CPUで検証しています。

## 手元のデータで試す

### 1. 代表的なデータからモデルを作る

~~~sh
python -m goodcover train train.npy -o model.gcm --report training.json
~~~

`train.npy` は手元のサンプルです。動作例を生成する場合は `python examples/make_features.py --out demo_run` を実行し、`demo_run/train.npy` と `demo_run/features.npy` を使ってください。

- **局所 PCA** が既定です。重なりのある初期チャートを作り、交差の連結成分を記録する多重神経の統合規則に従って候補を作ります。各チャートに局所線形モデルを当て、検証データの誤差とデコーダ込みの実容量で候補を選びます。
- **チャート AE** は `--method cae` で選びます。元の研究のゲートと局所オートエンコーダを学習し、検証用の誤差予算で分割・統合を決めます。ニューラルネットの学習時間とモデルの容量は入力によって大きく変わります。
- 列の単位が大きく違う場合は `--standardize` を試せます。学習点のみを使って列ごとの中心と尺度を推定し、復元時に元の単位へ戻します。標準化は距離や類似性の意味を変えます。
- `--latent 16` は潜在次元を固定します。次元を下げすぎると、後で量子化ビット数を上げても情報は戻りません。まず自動設定で試します。
- 入力の全行から既定では最大8,192件を無作為抽出し、重複をまとめて学習・検証・テストに約70%・15%・15%で分離します。抽出上限は `--sample-limit`、乱数は `--seed` で調整できます。異なるベクトルが12件以上必要です。圧縮時には重複も含め全件を処理します。
- 連続時刻や同一人物のベクトルが混じる場合、内部のランダム分割だけでは将来時点や別人への性能を判断できません。先に期間やグループ別にファイルを分け、完全に別の入力でも評価してください。

### 2. 未知の配列を圧縮する

~~~sh
python -m goodcover compress features.npy -m model.gcm -o features.gcz --report metrics.json
~~~

入力とモデルの最終軸の長さ、列順、単位を揃えます。上限を省いた場合は、保存前に実測した `max_abs` と `relative_l2` を確認してください。たとえば数値ごとに元の単位で0.01以下の誤差が必要なら、次のようにします。

~~~sh
python -m goodcover compress features.npy -m model.gcm -o bounded.gcz --max-error 0.01
~~~

誤差の指定は各スカラーに適用します。点ごとのユークリッド距離やモデルの平均二乗誤差とは異なります。圧縮器は必要に応じて量子化した残差を加えます。保存前に実際の圧縮バイト列を復元し、出力の浮動小数点型への丸めを含め、全要素を照合します。表現や検査に失敗したときは保存しません。別環境で極端に厳しい上限を使う場合は、復元側でも `compare` で丸めの影響を確認してください。

| 設定 | 選ぶ場面 |
|---|---|
| `--bits 8` | 潜在座標を8ビットに量子化。既定は10ビットで指定範囲は2〜16 |
| `--external` | 同じモデルで多数のファイルを送り、受信側にもそのモデルがある場合。重みを省き、復元時に同じモデルを照合 |
| `--route gate` | CAE 学習時のゲートをそのまま使う場合 |
| `--route best` | 各チャートで一度復元し、正規化空間で誤差が最小のものを選ぶ場合 |
| `--route refine` | CAE の選択後、デコーダ上で潜在座標を最大4回調整する場合。潜在64次元まで |
| `--require-smaller` | 圧縮ファイル単体が元ファイルと配列本体の両方より小さくなる場合だけ保存 |
| `--skip-npz` | 大きな入力で比較用の可逆 NPZ 計測を省略 |

既定の `auto` は潜在16次元以下の CAE で `refine`、それ以外で `best` です。補正なしで誤差が大きい場合、ビット数より先に学習データの代表性・列順・次元数を確認してください。

### 設定を比較する

許容誤差がまだ決まっていない場合、同じモデルで圧縮したいデータに近い検証用の配列を使います。次のコマンドをソースのルートで実行すると、6、8、10、12ビットのそれぞれについて、誤差制限なし、上限0.01、上限0.001での復元誤差と実容量を測ります。圧縮ファイルは残しません。上限の数字は元の単位に合わせて変更できます。

~~~sh
python -m examples.compare_settings validation.npy -m model.gcm --max-error 0.01 0.001 --out settings.csv
~~~

`Ratio` はファイル単体、`First use` は外部モデルを1回送った分も含む圧縮率です。最後の列は相対 L2 誤差です。列名を含むCSVでは `--header` を付けます。モデル共有時は `--external` を付けて比較します。設定を決めたら別のデータで再検証してください。[同梱例の実測表](../benchmarks/sample_settings.csv)も参照できます。

### 3. 復元して比較する

~~~sh
python -m goodcover inspect features.gcz
python -m goodcover decompress features.gcz -o restored.npy
python -m goodcover compare features.npy restored.npy
~~~

外部モデル方式だけは `decompress` に `-m model.gcm` を付けます。取り違えやファイルの破損を検出した場合、結果を保存しません。復元後の配列は既定で1 GiBまでです。大きなファイルを扱う場合はメモリを確認し、`--max-mib 2048` などを指定してください。チャンクごとに推論しますが、圧縮ファイルと復元先の配列はメモリ上に持ちます。CSVの読み込みにも作業領域が必要です。

## 入出力と結果の読み方

- `.npy` は実数の配列です。1〜32軸に対応し、1軸だけなら1件の特徴ベクトルです。float16・32・64の精度を維持します。整数は絶対値が2の53乗以下の場合に受け付け、float64に復元します。オブジェクト、複素数、NaN、無限大、空配列には対応しません。
- `.csv` はUTF-8、カンマ区切りの数値行列です。列名を含む場合は学習・圧縮・比較で `--header` を指定します。列名は重複不可です。双方に列名がある場合は順序も検査します。復元先を `.csv` とすると列名も戻ります。空白や小数の表記は元のテキストと異なります。
- `compression_ratio` は入力配列本体のバイト数を圧縮ファイルの実容量で割った値です。CSVの配列本体はfloat64換算です。1未満なら容量が増えています。`ratio_vs_float32` は同じ個数をfloat32にした場合、`input_file_ratio` は元ファイルそのものとの比較です。
- `first_use_ratio` は外部モデルを1回転送する場合の容量も含みます。`lossless_npz_bytes` は同じ配列だけを `np.savez_compressed` に渡した実容量です。可逆保存が有利なときはその旨を表示します。
- `rmse` は要素単位の二乗平均平方根誤差、`max_abs` は最大絶対誤差、`relative_l2` は誤差配列のノルムを入力配列のノルムで割った値です。入力のノルムが0なら相対誤差は未定義です。相対誤差10%超の警告は利用上の目安です。
- `mean_cosine` は両方のノルムが0でないベクトルだけの平均です。有効な件数は `cosine_rows` で確認します。
- モデルとデコーダは学習結果を含み、ヘッダー付きCSVでは列名も保存されます。ファイルには破損検査があります。機密情報の保護には別途適切な保管方法が必要です。
- 出力先が存在すると既定で停止します。CLIで既存の出力を置換する場合のみ `--force` を使います。入力ファイルやモデルは指定できません。

## 既存の研究モデルを使う

~~~sh
python -m goodcover export atlas_cloud/results/torus6000/cloud.pt -o torus.gcm
python -m goodcover compress atlas_cloud/torus6000.csv -m torus.gcm -o torus.gcz --max-error 0.01
python -m goodcover decompress torus.gcz -o coordinates.csv
~~~

この例は学習に使った点も含む動作確認です。`-m` に信頼できる出所の `.pt` を直接渡すこともできます。対応するのは本リポジトリの ChartAE 形式です。`.gcm` に変換すれば、以後の圧縮と復元はNumPyだけで行えます。

## Python API

~~~python
import numpy as np
from goodcover import Model, fit, encode_checked, decompress, quality

train = np.load("demo_run/train.npy", allow_pickle=False)
x = np.load("demo_run/features.npy", allow_pickle=False)
model, training = fit(train, method="linear")
portable = Model.from_bytes(model.to_bytes())
archive, metrics = encode_checked(x, portable, bits=10, max_error=0.01)
restored = decompress(archive)
assert restored.shape == x.shape
assert quality(x, restored)["max_abs"] <= 0.01
print(metrics["compression_ratio"], metrics["mean_cosine"])
~~~

`compress` は圧縮バイト列のみを返す低水準APIです。保存前に誤差を照合するには `encode_checked` または `compress_file` を使ってください。

## 実装と評価

- [モデルと符号化](../goodcover/model.py) · [ファイル仕様](format.md) · [学習と検証](../goodcover/training.py) · [圧縮・復元](../goodcover/codec.py)
- [200件の比較実験](../benchmarks/README.md) · [元のCAEの評価条件](../atlas_cloud/REPORT.md)
- リポジトリのルートで `python -m unittest discover -v` を実行します。全テストには `.[cae]` が必要です。
- Windows版の再ビルドは Python 3.12、Tk、PyTorch CPU版、NumPy、SciPy、Pillow、PyInstallerを導入した環境で `./tools/build_windows.ps1 -Python python` を実行します。新規の `dist/GoodCover` にアプリ、例、ライブラリの表示を作成します。
