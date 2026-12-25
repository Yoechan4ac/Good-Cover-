"""Optional static inspection of a saved cover. Only NumPy and matplotlib are needed."""
from pathlib import Path
import argparse
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def draw(folder, dest, lang="auto"):
    folder = Path(folder)
    packed = np.load(folder/"cover.npz", allow_pickle=False)
    q = packed["points"]
    report = json.loads((folder/"cover.json").read_text(encoding="utf8"))
    mask = packed["active"]
    count = mask.sum(axis=1)
    hist = np.bincount(count)
    totals = mask.astype(int).T @ mask.astype(int)
    j, k = np.unravel_index(np.argmax(np.triu(totals,1)),totals.shape)
    if j==k:
        j,k=0,1
    # Project in a plane containing the direction to the selected patch.
    if q.shape[1] == 1:
        xy = np.column_stack([q[:,0],np.zeros(len(q))])
    else:
        u = q[mask[:,j] | mask[:,k]].mean(0)
        if np.linalg.norm(u)<1e-10:
            u = np.linalg.svd(q,full_matrices=False)[2][0]
        u /= np.linalg.norm(u)
        v = np.linalg.svd(q-np.outer(q@u,u),full_matrices=False)[2][0]
        xy = np.column_stack([q@v,q@u])
    japanese = lang == "auto" and any(f.name=='Meiryo' for f in font_manager.fontManager.ttflist)
    if japanese:
        plt.rcParams['font.family'] = 'Meiryo'
    navy, grey = '#16324c','#4c6278'
    colors = ['#bdcbd6','#167da5','#ca7727','#632b89']
    fig = plt.figure(figsize=(11.5,5.75),dpi=140,facecolor='#fcfdfd')
    fig.text(.048,.91,'点群から推定した初期被覆' if japanese else 'Initial cover estimated from coordinates',
             color=navy,fontsize=18,fontweight='bold')
    point_label = "training points" if (folder / "training.json").is_file() else "points"
    cap = (f'学習点 {len(q):,}   /   チャート {mask.shape[1]} 枚   /   近傍数 {report["neighbors"]}   /   半径倍率 {report["scale"]:.2f}'
           if japanese else f'{len(q):,} {point_label}   /   {mask.shape[1]} charts   /   k = {report["neighbors"]}   /   radius scale = {report["scale"]:.2f}')
    fig.text(.049,.842,cap,color=grey,fontsize=11)
    ax = fig.add_axes([.03,.21,.51,.55])
    tags = mask[:,j].astype(int)+2*mask[:,k].astype(int)
    for i in range(4):
        subset = xy[tags==i]
        ax.scatter(subset[:,0],subset[:,1],s=5 if not i else 11,lw=0,c=colors[i],alpha=.65 if not i else .93)
    ax.set_aspect('equal',adjustable='datalim')
    ax.autoscale(enable=True,tight=True)
    ax.axis('off')
    fig.text(.048,.774,'重なりが最も大きい2領域の投影' if japanese else 'Projection of the two charts with the largest overlap',color=navy,fontsize=12)
    labels = [f'A ({j})',f'B ({k})','共通部分' if japanese else 'Shared']
    for x,i,lab in zip((.055,.195,.335),(1,2,3),labels):
        fig.text(x,.127,'●',color=colors[i],fontsize=12)
        fig.text(x+.021,.13,lab+'   '+format((tags==i).sum(),','),color=navy,fontsize=10)
    fig.text(.05,.065,'A・B は相手に含まれない点のみ集計。灰色は両方の外側。' if japanese else 'A and B omit the shared points. Gray points are outside both.',color=grey,fontsize=8.6)
    ax = fig.add_axes([.62,.185,.29,.53],facecolor='none')
    fig.text(.566,.774,'1点が属するチャートの数' if japanese else 'Chart memberships per point',color=navy,fontsize=12)
    levels=np.arange(1,len(hist))
    ax.barh(levels,hist[1:],color='#187f78',height=.59)
    for i in levels:
        ax.text(hist[i]+hist.max()*.035,i,f'{hist[i]:,}',ha='left',va='center',fontsize=10,color=navy)
    ax.set_yticks(levels,[str(i)+(' 枚' if japanese else '') for i in levels],color=grey)
    ax.set_xlim(0,hist.max()*1.13)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(axis='both',length=0)
    for line in ax.spines.values():
        line.set_visible(False)
    footer=(f'未被覆 {hist[0]} 点　　平均 {count.mean():.2f} 枚 / 点' if japanese else
            f'Uncovered {hist[0]}    Mean {count.mean():.2f} charts per point')
    fig.text(.566,.115,footer,color=grey,fontsize=10)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,default=Path("coverage.png"))
    p.add_argument("--lang", choices=("auto", "en"), default="auto",
                   help="Use English labels (en) or Japanese when Meiryo is available (auto).")
    args=p.parse_args()
    draw(args.folder,args.out,args.lang)

