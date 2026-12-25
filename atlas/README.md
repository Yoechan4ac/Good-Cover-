# 交差の成分を保存するチャート統合

**日本語** · [English](README.en.md)

[研究ノート](research.md) に判定条件と予備実験をまとめました。[HTML版](research.html) はダウンロードしてオフラインで読めます。

## 再現方法

Python 3.9.13、NumPy 1.24.2 で確認しました。GPU、外部データ、学習済みモデルは使いません。NumPy が利用可能な Python で、展開したファイルがあるフォルダーから以下を実行してください。

~~~text
python -B test_atlas.py
python -B experiment.py
python -B autoencoder.py
python -B sampling.py
python -B noise.py
python -B summarize.py
~~~

既定では rerun に新しいデータができます。results は同梱の測定値です。autoencoder.py は experiment.py が生成した steps.csv を参照します。動作確認だけなら experiment.py --seeds 1 に続けて autoencoder.py --steps 30 と実行できます。少数シードでは区間推定を行わないでください。CPUや線形代数ライブラリによっては丸めや同点候補の順序で値が変わります。実行時のアサーションを無効化しないでください。

## ファイルと記録の単位

- nerve.py は標準ライブラリのみで使えます。cells[S][p][i] は添字集合 S の交差の第 p 成分を含む、i を除いた交差の成分番号です。番号は S 内でのみ有効です。merge は入力を変更せずに新しい辞書を返します。既存の境界辞書を共有するので読み取り専用として扱ってください。merge 自体は対照実験のために危険な操作も許します。呼び出し前に allowed を使います。
- experiment.py が出力する steps.csv は、1行が統合直前または停止時の状態です。space、seed、rule、order で経路を特定します。rule は link が通常のリンク条件、forest が閉路検査、pair が2領域のみによる対照です。order は候補を調べる順です。terminal は停止時に1、colors は元の頂点ごとの所属先、next_merge は「残すラベル-吸収するラベル」です。
- edges と triangles は成分を区別した辺数と面数です。b0〜b2 は多重神経のベッチ数で、plain_b0〜plain_b2 は成分を区別しない場合の値です。末尾が ok の列は各空間の目標ベッチ数と一致すれば1です。overlap_holes は単独領域を含む全非空交差について、元のメッシュから求めた β₁+β₂ の総和です。独立の検査を無効にしていません。
- summary.csv は停止時の集計です。ok_multinerve、ok_plain、defect_runs は試行数です。ae.csv は PCA 順の選択した各状態で別途学習した局所AEの成績です。link_stop と forest_stop は各手法の停止時、forest_at_link_k は同一シードのリンク停止枚数、末尾 k9 と k6 は固定枚数を示します。
- sampling.py は4面の観測状態を列挙して sampling.csv を書き出します。unsafe_accept は全試行での危険な許可確率、risk_given_candidate は2回の候補がそろった場合の条件付き確率です。
- noise.py はラベル置換を模擬し、noise.csv を書き出します。wrong は全試行を分母とします。球面では危険な許可、円板では不必要な拒否です。abstain は保留の割合です。
- summarize.py --out results で、同梱データを直接集計できます。20シード時のみ、自由度19の t 分布の分位点を使った参考区間を表示します。

## 4枚から3枚への最小例

~~~python
from itertools import combinations
from nerve import ordinary, allowed, merge, betti
k = ordinary(combinations(range(4), 3))
assert not allowed(k, 0, 1, "link")
assert allowed(k, 0, 1, "forest")
h = merge(k, 0, 1)
assert betti(h) == (1, 0, 1)
assert betti(ordinary(h)) == (1, 0, 0)
assert not allowed(h, 2, 3, "forest")
~~~

普通の神経から開始するには、初期被覆が通常の良い被覆と分かっている必要があります。既に非連結な交差がある入力では、成分を区別した辞書と面写像が必要です。観測した点の集合をそのまま開被覆と見なすことはできません。
