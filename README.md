# Good Cover － 特徴量の圧縮・復元と点群のチャート学習

**日本語** · [English](README.en.md)

**[特徴量を圧縮・復元する](docs/codec.md)** · [Windows 版の操作](docs/windows-ja.txt) · [200件の比較結果](benchmarks/README.md) · [ファイル仕様](docs/format.md)

数値の入った `.npy` と `.csv` を学習済みモデルで圧縮できます。最後の軸を特徴量として扱い、任意の先行軸と行順を維持します。圧縮ファイル `.gcz` は既定でデコーダを内蔵し、復元には Python と NumPy だけで足ります。

## まず圧縮を試す

Python 3.12 の仮想環境で、リポジトリのルートから実行します。下の例は学習用と圧縮用に別々の128次元の特徴量を作り、元のチャートオートエンコーダ（CAE）を学習します。

~~~sh
python -m pip install ".[cae]"
python examples/make_features.py --out demo_run
python -m goodcover train demo_run/train.npy --method cae -o demo_run/model.gcm
python -m goodcover compress demo_run/features.npy -m demo_run/model.gcm -o demo_run/features.gcz --max-error 0.01
python -m goodcover decompress demo_run/features.gcz -o demo_run/restored.npy
python -m goodcover compare demo_run/features.npy demo_run/restored.npy
~~~

画面で使うには `python -m goodcover gui` を実行します。既存の `atlas_cloud/results/torus6000/cloud.pt` なども、そのモデルと同じ座標系の入力に使えます。軽量な局所 PCA を使う場合は `pip install ".[train]"` で導入し、学習時の `--method cae` を省きます。

**非可逆圧縮です。** `--max-error` は元の単位での各数値の絶対誤差の上限です。省略すると上限は設けません。保存前に実際のバイト列から復元して全数値を比較します。相関の強い人工特徴量で得た圧縮率は、任意の配列には当てはまりません。可逆 NPZ の実測容量と用途上の精度を確認してから採用してください。

## どの程度小さくなるか

チャート AE で手書き数字の分類器の128次元特徴量を圧縮したところ、5試行の平均で容量は元の約3.77分の1、復元前後の分類結果は99.70%一致しました。各数値の最大絶対誤差を0.01に制限すると、平均2.48倍の圧縮で判定の一致率は99.93%でした。デコーダ込みの測定です。

[比較実験](benchmarks/README.md)には、単一 PCA や通常の8ビット量子化が有利だった例も載せています。手元のデータでの設定選びには [ビット数と誤差上限の比較](docs/codec.md#設定を比較する) を使えます。

## 研究の背景

点群を重なりのある局所領域（チャート）で覆い、各領域で座標を圧縮・再構成する研究です。領域をまとめるときに穴などの位相的な情報を保ちつつ、再構成誤差をどこまで抑えられるかを調べます。

**点群の被覆や位相を調べるには、[点群版の使い方](atlas_cloud/README.md) から始めてください。** 座標だけを入力し、近傍グラフ上の距離から中心と半径を選びます。メッシュ、所属ラベル、正解のベッチ数は不要です。

![トーラスの学習点4,200点に対する初期チャートの重なりと所属枚数](atlas_cloud/results/coverage.png)

図は、6,000点のトーラスから学習用に選んだ4,200点を示したものです。左は特に重なりが大きい2枚のチャート、右は各点が初期チャート51枚のうち何枚に属するかを示しています。

## 研究ノートと実験記録

| 段階 | 調べたこと | 実装・再現手順 | 測定値 |
|---|---|---|---|
| 01 [交差の連結成分と多重神経](atlas/research.md) | チャート統合で穴を失わないために、どの交差を記録するか | [NumPy版](atlas/README.md) | [統合実験](atlas/results/summary.csv) |
| 02 [誤差制約付きの分割・統合](atlas_torch/REPORT.md) | 既知メッシュ上でチャートオートエンコーダ（CAE）の誤差と枚数をどう両立するか | [PyTorch版](atlas_torch/README.md) | [条件別集計](atlas_torch/results/summary.csv) |
| 03 [未知の点群からの初期被覆](atlas_cloud/REPORT.md) | どの程度の標本数で、座標から構成した神経のベッチ数が正解と一致するか | [点群版](atlas_cloud/README.md) | [全70試行](atlas_cloud/results/benchmark.csv) |
| 04 [学習済みチャートでの圧縮・復元](benchmarks/README.md) | デコーダを含めた容量と数値誤差、近傍検索の結果をどこまで両立できるか | [特徴量版](docs/codec.md) | [全150件](benchmarks/measurements.csv) |

段階01〜03は独立して実行できます。同名のモジュールは、それぞれその段階の実験に使った版です。これらの入力例は人工データで、測定値と保存モデルは各ディレクトリの `results/` にあります。段階04は段階03の被覆と統合規則を使い、人工データと手書き数字で評価しました。

## 点群版を試す

Python 3.12 の仮想環境を有効にし、リポジトリのルートから実行します。CPUで動作を確認しています。

~~~sh
cd atlas_cloud
python -m pip install -r requirements.txt
python cloud.py --input torus6000.csv --out my_cover
python plot_cover.py my_cover --out my_cover/coverage.png
~~~

被覆推定だけなら NumPy と SciPy のみで実行できます。全6,000点を使った例ではチャートが64枚生成されます。各点の所属と重みは `my_cover/membership.csv`、推定したベッチ数と警告は `my_cover/cover.json` に出力されます。

同じディレクトリで次を実行すると、学習点だけから初期被覆を作り、CAEを学習しながら分割・統合を行います。出力先には新規または空のディレクトリを指定してください。

~~~sh
python cloud.py --input torus6000.csv --cae --out my_train
python predict.py my_train/cloud.pt --input torus6000.csv --out reconstructed.csv
~~~

推論のみを試す場合は、`my_train/cloud.pt` を `results/torus6000/cloud.pt` に置き換えます。上の推論例は全入力の復元を確認するためのものです。独立に取り分けたテスト点の評価は [training.json](atlas_cloud/results/torus6000/training.json) に記録しています。

## 結果と限界

- **既知メッシュ**では、局所MSEと選択後MSEの上限を基準となる検証値の1.10倍、上位5%の平均を1.25倍としたとき、60試行中57試行でテスト時の3つの上限を満たしました。基準よりチャート数も減らせたのは、そのうち13試行です。
- **点群だけを使った70試行**では、全試行で全点を覆い、60試行でベッチ数が正解と一致しました。3次元空間のトーラスでは、1,200点で1/10、3,000点で10/10でした。全点を覆えても、連続空間のすべての非空交差が可縮であるという「良い被覆」の条件は保証できません。
- **点群とCAEを組み合わせた例**では、6,000点のトーラスで初期51枚を6枚に統合し、多重神経のベッチ数 (1, 2, 1) を保ちました。ただし、テストでの局所MSEは上限を約2.39%超えました。[4,200点の例](atlas_cloud/results/torus4200/training.json) では誤差は上限内でしたが、初期推定で欠落した2次の穴は復元されませんでした。

## 検証

点群版のディレクトリで次の2行を実行すると、既知メッシュ版の回帰テストを含む20件のテストと、7条件・各10試行の被覆推定を再実行できます。試行ごとの結果は [同梱のCSV](atlas_cloud/results/benchmark.csv) と比較可能です。なお、実行環境によって同距離の点の順序や丸めに違いが出ることがあります。

~~~sh
python -m unittest discover -v
python benchmark.py --out rerun_benchmark.csv
~~~
