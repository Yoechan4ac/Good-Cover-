# 座標だけから初期被覆を作る

**日本語** · [English](README.en.md)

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
2.
