# 誤差制約付きチャートオートエンコーダ

**日本語** · [English](README.en.md)

PyTorch で局所オートエンコーダとチャート選択器を学習し、検証誤差に応じてチャートを分割・統合する実験コードです。学習後の推論には点の座標だけを使います。既知の三角形分割と各標本の生成面は、学習・位相検査・局所誤差の算出に利用します。

- [実験結果と限界](REPORT.md)
- [全条件の集計](results/summary.csv)
- [トーラスの試行別結果](results/torus/metrics.csv) ／ [候補別の判定履歴](results/torus/events.csv)

## まず試す

Python 3.12.9、PyTorch 2.8.0+cpu、NumPy 2.2.6、Windows 上で動作確認しました。学習データはプログラム内で生成されます。

Python 3.12 の仮想環境を有効にし、この README のあるディレクトリで次を実行します。

~~~powershell
python -m pip install -r requirements.txt
python predict.py results/torus/models/torus_100_1.1.pt --out predictions.csv
python test_dynamic.py
python run.py --spaces torus --seed 100 --seeds 1 --out demo
python summarize.py demo
~~~

CUDA 版を使用する場合は対応する PyTorch を導入した環境で --device cuda を指定します。CUDA での実測はありません。

## 誤差の設定

- 既定値は --factors 1.1 --tail-factor 1.25 です。シードごとのリンク条件で停止した被覆を基準とします。局所MSEと選択後MSEはそれぞれの基準検証値の1.10倍まで、局所誤差が大きい上位5%の平均は基準の1.25倍まで許容します。
- --budget を使うと、局所MSE、選択後MSE、上位5%平均の順に絶対上限を指定できます。以下の数値は操作例で、全データで達成可能とは限りません。--factors と併用しません。
- --width は各更新で学習・比較する最大候補数です。--steps は各局所AE、--gate-steps は選択器の更新回数です。既定値はそれぞれ4候補、480回、700回です。
- --out には別の実験ごとに新しいフォルダーを指定してください。同じフォルダーで再実行するとCSVが上書きされ、前のチェックポイントが残る場合があります。

~~~powershell
python run.py --spaces torus --budget 0.012 0.008 0.050 --out absolute
python run.py --spaces sphere --factors 1.0 1.1 1.25 --tail-factor 1.25 --save-all --out sensitivity
~~~

既定では最初のシードの主条件（1.1倍を指定しなければ先頭の倍率）について適応後のモデルを保存します。--save-all は全シード・全倍率の適応後モデルを保存します。誤差条件を満たす解が見つからない場合は metrics.csv に source=infeasible と記録し、その条件のモデルは出力しません。検証上限は未知点での保証ではありません。

## 推論と遷移写像

~~~python
import torch
from cae import ChartAE

model, meta = ChartAE.load("results/circle/models/circle_100_1.1.pt")
x = torch.tensor([[1., 0.], [0., 1.]])
with torch.no_grad():
    ids, z = model.encode(x)
    x_hat = model.decode(ids, z)
    print(ids, z, x_hat, model.probabilities(x))
    torch.testing.assert_close(x_hat, model(x))
~~~

- ids は保存モデル内で0から始まるチャート番号です。model.groups[ids[i]] はその領域を構成する元の頂点番号です。遷移は model.transition(z, src, dst) で E_dst(D_src(z)) を計算します。src と dst の重なり上で利用してください。遷移の可逆性やコサイクル誤差を制約した学習は行っていません。
- predict.py の --input points.csv はヘッダーなしの有限な数値を想定します。円周は2列、球面は3列、トーラスは4列で、学習時の埋め込みと尺度に合わせてください。--input を省略すると同じ人工メッシュ上にテスト点を生成します。--out の列はチャート番号、潜在座標、再構成座標、点別MSEの順です。
- モデルには学習した選択器、現存する全局所AE、チャートと頂点の対応、メッシュ情報を保存しました。推論用の重みです。過去の却下候補やAdamの内部状態は含みません。

## 全結果の再現

~~~powershell
python run.py --spaces circle --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/circle
python run.py --spaces sphere --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/sphere
python run.py --spaces torus --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/torus
python summarize.py rerun
~~~

既存の results にはこの設定で実行した生データがあります。CPUは1プロセス当たり1スレッドに設定しました。機種・実装・丸めの違いにより同点近傍の順序が変わる場合があります。条件の確認は config.json を参照してください。

## 実装の見取り図

| ファイル | 内容 |
|---|---|
| surfaces.py | メッシュ、重心座標、独立した学習・検証・テスト標本 |
| nerve.py | 前段階の多重神経、リンク条件、閉路検査、F₂ 上のベッチ数 |
| topology.py | 位相を保つ統合、局所分割、初期被覆からの再構築、独立の検査 |
| cae.py | PyTorch の選択器、局所AE群、潜在座標、遷移、保存と再読込 |
| control.py | 誤差予算、分割・統合の探索、検証結果と重みの再利用 |
| run.py | 探索開始点の比較、最終評価、モデルと判定履歴の保存 |
| predict.py | 所属情報に依存しない入力点の再構成 |
| summarize.py | 実験集計と誤差上限の整合性検査 |
| test_dynamic.py | 11件の自動テスト |

## 実験ログの読み方

- metrics.csv は空間、シード、倍率、手法ごとに1行。link は通常のリンク条件のみ、forest は多重神経の閉路検査のみ、adaptive は誤差制約も課した選択です。source は fine、coarse、reference または infeasible です。
- k はチャート数、params は推論時の選択器と局所AEのパラメータ総数、edges は多重神経の辺数です。betti は多重神経のベッチ数、ordinary_ok は成分を区別しない通常の神経でも一致したかを示します。groups は各チャート内の元の頂点番号を空白、チャート間をセミコロンで区切ります。
- val と test は検証とテスト、local は局所MSE、routed は選択後MSE、tail は上位5%の平均、hit は選んだ領域が入力点を含む比率です。risk は3誤差の対上限比の最大値で、1以下なら ok=1 です。experts_trained は同じ空間・シードで全条件に使った局所AEの総学習数です。各行を合算しないでください。
- events.csv の start は探索の初期化、move は操作、before は操作前の枚数、candidate は提案後の枚数です。status=applied が探索中に採用した変更、over_budget は上限超過で拒否した統合、not_selected は他の候補や改善不足で見送ったものです。audit は採用済み操作の検査記録なので、操作数に重複計上しません。topology_blocked は候補列挙の際に位相条件などで除外した数で、同じ領域対を複数回数え得ます。
- summary.csv の splits と merges は両探索を合わせた内部操作、selected_splits と selected_merges は採用された探索経路のみの操作数です。saved_and_test_ok は基準より少ない枚数と、テストでの3上限の充足を同時に達成した試行数です。
