# 座標だけから初期被覆を作る

**日本語** · [English](README.en.md)

学習済みの `cloud.pt` で配列を圧縮し、別環境で復元するには [特徴量の圧縮・復元ガイド](../docs/codec.md) を参照してください。このページの `predict.py` は潜在座標と復元結果を一緒に検査するためのプログラムです。

前版の PyTorch チャートオートエンコーダ（CAE）に、点群からチャートの重なりを推定する処理を加えた独立実行版です。入力にメッシュ、チャート所属、内在次元、正解のベッチ数は不要です。

[実験結果と限界](REPORT.md) ／ [70試行の記録](results/benchmark.csv) ／ [推定器](cover.py) ／ [実行プログラム](cloud.py)

## 動作確認

このフォルダーを作業ディレクトリにします。Windows、Python 3.12.9、NumPy 2.2.6、SciPy 1.16.2、PyTorch 2.8.0+cpu、Matplotlib 3.10.3 で実行しました。被覆を作るだけなら NumPy と SciPy のみで動きます。別の Python 3.12 環境で全機能を使う場合は python -m pip install -r requirements.txt を利用できます。

同梱の6,000点で被覆の推定と描画を試すには、Python 3.12 の仮想環境を有効にして次を実行します。

~~~powershell
python -m pip install -r requirements.txt
python cloud.py --input torus6000.csv --out my_cover
python plot_cover.py my_cover --out my_cover/coverage.png
~~~

出力先には新規または空のディレクトリを指定してください。入力は変更しません。図のラベルを英語にするには、plot_cover.py に `--lang en` を追加してください。

## 自分の点群を使う

入力は1行1点とし、列は数値座標のみとします。CSVはカンマ区切りで、先頭行が列名の場合は --header を追加してください。配列形式では N行 D列の実数 .npy に対応します。行番号、クラス、色、時刻などを列に含めると、距離計算にも入ります。無限大、欠損値、複素数は受け付けません。重複座標をまとめた後、被覆推定だけなら8点以上、CAEまで実行するなら12点以上が必要です。これは動作の下限です。

~~~powershell
python cloud.py --input points.csv --out out_cover
python cloud.py --input points.npy --cae --out out_train
python predict.py out_train/cloud.pt --input unseen.csv --out reconstructed.csv
~~~

- 被覆だけを作るときは全点を使用します。--cae では重複座標を分割前にまとめ、学習約70%、検証約15%、テスト約15%に分離します。初期被覆の構築には学習点のみを使用します。このため、同じ入力でも両モードでチャート数が異なります。
- 推論用の unseen.csv はヘッダーなしで、学習時と同じ列順・同じ単位で指定します。predict.py は保存した学習平均と尺度を使い、元の単位で再構成します。出力は選択したチャート番号、潜在座標、復元座標、各点の座標当たりMSEです。
- 未知の点群用の入口は cloud.py です。run.py は旧版の既知メッシュとの比較用であり、学習の共通関数も提供します。

## Python から使う

~~~python
import numpy as np
from cover import fit_cover, PointCover

x = np.loadtxt("torus6000.csv", delimiter=",")
cover = fit_cover(x)
print(cover.report["betti"], cover.report["warnings"])
print(cover.membership.shape)  # 元の入力行数 × 初期チャート数
print(cover.faces[:3])        # 実際に共通の点を持つ極大単体
cover.save("saved_cover")

saved = PointCover.load("saved_cover")
mask, weights, distance = saved.extend(x[:10])
~~~

extend は各座標に最も近い学習点の所属と重みを返します。距離は元の単位です。遠い点にも割り当てるため、外れ値の判別には distance を確認してください。既存の神経は更新されません。ニューラルネットの選択器とは異なる処理です。

## どう作るか

1. 重複行をまとめ、学習点の平均を引き、中心からの距離の二乗平均平方根で全座標を一括除算します。各軸を別々に伸縮しないため、単位が大きく異なる特徴量は事前に整えてください。
2. ユークリッド距離による対称 k 近傍グラフを作ります。片側の点が相手を選んだ場合に辺を置きます。近傍数は原則 ceil(log₂ N) + 2 を8〜18に収め、上限を N−1 とします。局所PCAで分散の92%を説明する最少次元の中央値を、内在次元の目安にします。
3. 各連結成分で重心に近い実測点を1つ選び、そこからグラフ最短路距離に基づく最遠点サンプリングで中心を追加します。成分をまたぐ辺は補いません。候補数は原則 √N の切り上げを基準に約0.8倍、1倍、1.25倍とします。小標本では値を調整し、既定では最大64枚とします。
4. 各中心が受け持つ最近傍領域内の最大距離と、最も近い別の中心までの距離の半分のうち、大きい方を基本半径とします。これを1.05〜1.70倍の範囲で0.05刻みに比較します。各点は、少なくとも最近傍の中心の球に入ります。
5. 各点の所属集合とその部分集合から神経を作ります。3つの領域が2つずつ重なっても、共通の点がなければ三角形を作りません。各半径で F₂ 上のベッチ数を算出します。
6. 各中心数ではグラフと成分数が合う候補を優先し、ベッチ数が連続して一致する半径区間の長さ、区間の中央への近さ、1点だけで支えられる極大単体の少なさなどで選びます。中心数間では成分数の整合、同じベッチ数への賛成数、区間の長さなどを優先します。なお、安定して誤った値を取る場合もあります。
7. 採用した各球に対して、中心からのグラフ距離を半径で割った値を t とし、球内では exp(−2t²)、球外では0を割り当てて点ごとに正規化します。この重みがゲート学習の教師になります。

### 調整できる値

| 引数 | 意味 |
|---|---|
| --neighbors 12 | k 近傍グラフの近傍数を固定 |
| --charts 40 | 初期中心数を固定。正解チャート数を要求するものではない |
| --scale 1.35 | 半径倍率を固定。1以上。固定時は半径間の安定性を評価できない |
| --dim 2 | 局所AEとPCAの潜在次元を指定 |
| --seed 100 | データ分割とニューラルネット学習の乱数 |
| --width 4 | 1回の更新で評価する候補数の上限 |
| --steps 480 ／ --gate-steps 700 | 局所AEと選択器の更新回数 |
| --factor 1.10 ／ --tail-factor 1.25 | 2つの平均MSEと誤差上位5%平均の対基準倍率 |
| --budget 0.02 0.01 0.06 | 正規化した座標で、局所MSE、選択後MSE、上位5%平均の絶対上限を順に指定。倍率指定より優先 |
| --device cpu | CPUで検証。CUDA対応環境では cuda も選択可能だが未実測 |

非空交差の全次数を列挙する計算量を制御するため、1点が8枚以上に属する候補は除外します。交差そのものを切り捨ててはいません。全候補が除外されたとき、自動設定では中心数を約75%に減らして再試行し、警告を残します。固定中心数で有効候補がなければエラーになります。中心数を K としたとき、距離用の配列は N × K、グラフは疎行列です。大規模データや高次元データでは、計算時間とメモリ消費を確認してください。

## 出力の見方

| ファイル | 用途 |
|---|---|
| membership.csv | 元の各行の分割先、最近傍学習点IDと距離、初期チャート番号とその重み。番号と重みは同じ順の空白区切り |
| landmarks.csv | 中心の元座標、元の距離単位のグラフ半径、所属学習点数 |
| overlaps.csv | 非空交差を支える点数と、その点だけに制限した近傍グラフの成分数 |
| scales.csv | 各中心数・半径でのベッチ数、最大交差次数、連続一致区間の長さ、最終採用行 |
| cover.json ／ cover.npz | 推定値、警告、極大単体、正規化した学習点、所属行列、重み、元の学習行への対応 |
| training.json | CAE実行時の設定、初期・最終ベッチ数、誤差予算、テスト結果 |
| final_membership.csv ／ events.csv | 最終所属、分割・統合の判定履歴 |
| cloud.pt | 検証予算を満たしたモデルの重み、初期チャートのグループ、正規化パラメータ |

番号は0始まりです。train_id は、重複をまとめて辞書順に並べた学習点の番号です。最終所属を元の行に対応させるには、membership.csv の nearest_train_id と final_membership.csv の train_id を照合します。training.json のMSEは正規化後の値であり、元の単位のMSEに戻すには input_scale の二乗を掛けます。

## 検証と再現

~~~powershell
python -m unittest discover -v
python benchmark.py --out rerun_benchmark.csv
python cloud.py --input sphere3000.csv --cae --out rerun_sphere
python cloud.py --input torus4200.csv --cae --out rerun_torus4200
python cloud.py --input torus6000.csv --cae --out rerun_torus6000
~~~

各デモCSVは、examples.py に --seed 27、--shape（sphere または torus）、およびファイル名の点数に対応する --n を指定して生成したものです。20件のテストには、重複行、離れた成分、偽の三重交差の防止、高次交差時の再試行、保存と再読込、CAEとの接続、および従来版の回帰テストを含みます。
