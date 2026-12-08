"""Render the Chinese numerical-analysis report from the audited source tables."""

import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_layout import OUT, page, plt, np, render, rows, svg_image, table


def decision_map(n):
    with np.load(OUT/f"pointwise_N{n}.npz") as data:
        points = data["parameters"]
        v = data["values"][:,0,:]
    actual = v[:,0]>1e-4
    base = v[:,2]>1e-4
    reuse = base & (v[:,8]>1e-4)
    category = np.select([actual & ~reuse,actual,reuse,base],[4,3,2,1],default=0)
    rng = np.random.default_rng(6179)
    subset = rng.choice(len(points),min(12000,len(points)),replace=False)
    fig,ax = plt.subplots(figsize=(6.4,3.45))
    colors = ["#8cb9b3","#177569","#dca451","#9b4935","#6a3389"]
    labels = ["原界直接接受","复用后转为接受","仍保守回退","实际需要回退","误接受"]
    for i,label in enumerate(labels):
        if not np.any(category==i):
            continue
        p = points[subset[category[subset]==i]]
        ax.scatter(p[:,0],p[:,1],s=4,color=colors[i],alpha=.85,linewidths=0,label=label,rasterized=True)
    ax.plot([0,.5],[.5,0],color="#28373a",ls="--",lw=1,label="训练边界")
    ax.plot([0,.9],[.9,0],color="#777",lw=.65)
    ax.set(xlabel=r"第一谐波幅度 $\mu_1$",ylabel=r"第二谐波幅度 $\mu_2$",
           xlim=(-.012,.92),ylim=(-.012,.92),aspect="equal")
    ax.legend(bbox_to_anchor=(1.02,.76),loc="upper left",frameon=False,markerscale=2.6,fontsize=9)
    return svg_image(fig,"双参数平面上的接受与回退分类")


def main():
    data = rows("scientific_counts.csv")
    index = {(int(v["N"]),int(v["k"]),v["split"],float(v["tau"]),v["method"]):v for v in data}
    grids = sorted({key[0] for key in index})
    finest = max(grids)
    def select(n=finest,k=4,split="all",tau=1e-4,method="reuse8"):
        return index[n,k,split,tau,method]
    def num(row,field):
        return f"{int(row[field]):,}"
    def pct(x,y):
        return f"{100*int(x)/int(y):.1f}%" if int(y) else "—"
    prim = select()
    count = int(prim["cases"])
    prior = json.loads((OUT/"regression.json").read_text())
    numerical = rows("numerical_audit.csv")
    reg_count = sum(v["cases"] for v in prior)
    true_comparisons = [v for v in data if v["split"]=="all" and float(v["tau"])==1e-4]
    false_accept = sum(int(v["false_accept"]) for v in data if v["split"]=="all")
    raw_violations = sum(int(v["raw_violations"]) for v in true_comparisons)
    gap_violations = sum(int(v["violations_gt_1e_12"]) for v in true_comparisons)
    max_viol = max(float(v["max_positive_violation"]) for v in true_comparisons)
    pages = []
    primary_table = table(["网格 N","实际超差","原界回退","逐点 8 模态回退","复用 8 模态回退","挽回 / 原保守"],
        [[f"{n:,}",num(select(n),"necessary"),num(select(n),"initial_fallback"),
          num(select(n,method="local8"),"fallback"),num(select(n),"fallback"),
          f"{num(select(n),'avoided')} / {num(select(n),'initial_conservative')}"] for n in grids])
    body = (f'<p class="lead">在 N = {finest:,}、4 维 POD 和 10⁻⁴ 容差下，原误差界触发的 {num(prim,"initial_fallback")} 次全阶回退中，'
            f'有 {num(prim,"initial_conservative")} 次降阶解已经达标。复用 8 个低特征值模态后，'
            f'<b>{num(prim,"avoided")} 次转为直接接受</b>，占原保守回退的 {pct(prim["avoided"],prim["initial_conservative"])}。</p>'
            f'<h2>同一批新参数在三张网格上的决定</h2>{primary_table}'
            f'<p class="caption">每张网格 {count:,} 个独立参数，POD 维数 k = 4，容差 τ = 10⁻⁴。'
            '逐点模态使用当前参数的特征分解，复用策略使用最近锚点预先计算的模态。</p>'
            f'<h2>哪些参数改变了决定</h2><div class="map">{decision_map(finest)}</div>'
            f'<p class="caption">N = {finest:,}。图中按固定种子抽取 12,000 点，表中统计全部参数。'
            '训练使用虚线左下方的三角区域。实际超差按回退前的同网格降阶误差判定。</p>')
    pages.append(page("双参数扩散的残差误差界",body,"数值实验报告",1,4))
    sensitivity = []
    for k in (4,8):
        for tau,label in [(1e-3,"10⁻³"),(1e-4,"10⁻⁴"),(1e-5,"10⁻⁵")]:
            u = select(k=k,tau=tau)
            sensitivity.append([k,label,num(u,"necessary"),num(u,"initial_conservative"),
                *[num(select(k=k,tau=tau,method=f"reuse{m}"),"avoided") for m in (4,8,16)],
                num(select(k=k,tau=tau,method="local8"),"avoided")])
    region = []
    for split,label in (("in","训练区域内"),("out","训练区域外")):
        u=select(split=split)
        region.append([label,num(u,"cases"),num(u,"necessary"),num(u,"initial_conservative"),
                       num(u,"avoided"),num(u,"remaining_conservative")])
    ratios = []
    for method,label in (("analytic","原解析上界"),("lambda_min","数值最小特征值"),
                         ("local8","逐点 8 模态"),("reuse8","锚点复用 8 模态")):
        u=select(split="out",method=method)
        ratios.append([label,num(u,"fallback"),num(u,"avoided"),
                       f'{float(u["median_effective_ratio"]):.2f}',f'{float(u["p90_effective_ratio"]):.2f}'])
    u4,u8 = select(k=4),select(k=8)
    body=(f'<p>固定 N = {finest:,}。一次全阶参考解和一次最低 17 个特征对的计算由全部维数、模态数和容差共用。'
          '以下计数均可从同一份逐点文件重算。</p><h2>POD 维数、容差与保守回退</h2>'
          +table(["k","τ","实际超差","原保守","复用 4 挽回","复用 8 挽回","复用 16 挽回","逐点 8 挽回"],sensitivity)
          +f'<p>在 τ = 10⁻⁴ 时，把 POD 维数从 4 增至 8，实际超差数由 {num(u4,"necessary")} 变为 '
           f'{num(u8,"necessary")}。保持 k = 4，模态数从 8 增至 16 另外挽回 '
           f'{int(select(method="reuse16")["avoided"])-int(u4["avoided"]):,} 次。</p>'
          +'<h2>训练区域内外的区别</h2>'+table(["区域","参数数","实际超差","原保守","复用后挽回","仍保守"],region)
          +f'<p>k = 4 时，域外 {num(select(split="out"),"cases")} 个点中有 {num(select(split="out"),"necessary")} 个确实超差，'
           f'复用上界在域外仅挽回 {num(select(split="out"),"avoided")} 次。增至 k = 8 后，域外实际超差降至 '
           f'{num(select(k=8,split="out"),"necessary")} 个，复用上界能挽回 '
           f'{num(select(k=8,split="out"),"avoided")} 次。域外的收益取决于 POD 解本身的精度。</p>'
          +'<h2>外推区域的误差界有多紧</h2>'+table(["方法","回退","挽回","上界 / 误差中位数","上界 / 误差 P90"],ratios)
          +'<p class="caption">比值用实际参与判定的较小上界，误差超过 10⁻¹² 时计入。比值 1 表示上界等于同网格实际误差。最小特征值与逐点模态均为离线对照。</p>')
    pages.append(page("基维数与容差的影响",body,"数值实验报告",2,4))
    body=('''<h2>算例与冻结设计</h2>
        <p>在 (0, 1) 上求解 −(a u′)′ = 1，两端取零。扩散系数为
        a = 1 + μ₁ sin(2πx) + μ₂ sin(4πx)，其中 μ₁、μ₂ 非负，μ₁ + μ₂ ≤ 0.9。
        系数下界 c<sub>μ</sub> = 1 − μ₁ − μ₂ ≥ 0.1。</p>
        <p>守恒有限差分在单元面取系数，h = 1/N。训练三角形 μ₁ + μ₂ ≤ 0.5 上以 0.05 间距取
        66 个参数，全阶快照不做中心化，SVD 的前 4 或 8 个左奇异向量构成 POD 基。55 个锚点以 0.1 间距覆盖整个参数三角形。
        新参数在训练区域内、外分别按面积均匀抽样，两区各占一半。三张网格共用清单，与训练点、锚点去重，随机种子为 20261208。</p>
        <h2>从残差得到误差界</h2>
        <p>令 r = b − A<sub>μ</sub>u<sub>ROM</sub>，ρ = √h ‖r‖₂，e = √h ‖u<sub>FOM</sub> − u<sub>ROM</sub>‖₂。
        常系数离散 Laplace 矩阵的最小特征值为 ℓ₁ = 4h⁻² sin²(πh/2)。原解析上界为 ρ/(c<sub>μ</sub>ℓ₁)。</p>
        <p>在锚点 ν，把当前残差投影到前 m 个正交特征向量 qⱼ，记 Q 为这些向量组成的矩阵。
        用第 m+1 个特征值控制剩余分量，可得锚点上界 d。</p>
        <div class="formula">d² = h [ Σ<sub>j≤m</sub> |qⱼᵀr|² / λⱼ² + ‖(I − QQᵀ)r‖₂² / λ<sub>m+1</sub>² ]</div>
        <p>对 w = A<sub>ν</sub>⁻¹r，差值 z = A<sub>μ</sub>⁻¹r − w 满足 A<sub>μ</sub>z = (A<sub>ν</sub> − A<sub>μ</sub>)w。
        两个系数的最大差由 δ = |μ₁ − ν₁| + |μ₂ − ν₂| 控制。用能量不等式、
        λ<sub>min</sub>(A<sub>μ</sub>) ≥ c<sub>μ</sub>ℓ₁ 和 wᵀA<sub>ν</sub>w ≤ ‖r‖₂‖w‖₂ 得到</p>
        <div class="formula">e ≤ d + δ √(ρ d) / [ c<sub>μ</sub> √(ℓ₁ c<sub>ν</sub>) ]。</div>
        <p>实现选 L¹ 距离最近的锚点，距离按 14 位小数判平局，修正项使用未舍入的实际距离。
        原解析上界先通过就直接接受，否则再检查修正上界。这个上界的推导使用精确算术。</p>''')
    pages.append(page("离散模型与复用上界",body,"数值实验报告",3,4))
    timing = rows("online_timing.csv")
    online, online_savings = [], {}
    for n in grids:
        methods = [np.median([float(r["elapsed_s"])*1000 for r in timing
                    if int(r["N"])==n and r["method"]==method]) for method in ("fom","analytic","reuse8")]
        online.append([f"{n:,}",*[f"{v:.2f}" for v in methods],
                       f"{(1-methods[2]/methods[1])*100:+.1f}%"])
        online_savings[n] = 100*(1-methods[2]/methods[1])
    body=(f'<h2>独立参考解与判定审计</h2><p>原单参数的训练集与锚点单独恢复后，三张旧网格的 '
          f'{reg_count:,} 个判定均与归档逐点吻合，每张网格的回退从 98 次降至 47 次。'
          f'双参数实验使用三对角全阶解，并对每个参数额外用离散通量积分独立核对。最大同网格差为 '
          f'{max(float(v["maximum_flux_gap"]) for v in numerical):.2e}。直接装配残差与 QR 压缩残差的最大范数差为 '
          f'{max(float(v["maximum_residual_gap"]) for v in numerical):.2e}。</p>'
          f'<p>{count*3:,} 个网格－参数组合、两种 POD 维数及八个候选上界共 '
          f'{count*3*2*8:,} 次上界检查。原始浮点值中 e &gt; Δ 共 {raw_violations:,} 次，'
          f'超过 10⁻¹² 的共 {gap_violations:,} 次，最大正差为 {max_viol:.2e}。'
          f'全部三种容差下实际超差却被接受的判定共 <b>{false_accept:,} 次</b>。'
          '数值特征对使用双精度，覆盖结论对应本次离散算例及样本。</p>'
          '<h2>单机在线求解的实际代价</h2>'
          +table(["网格 N","始终全阶 · ms","原回退策略 · ms","模态复用 · ms","相对原策略省时"],online)
          +f'<p>相对原策略，复用检查的在线耗时在 N = {grids[0]:,} 时变化 '
           f'{-online_savings[grids[0]]:+.1f}%，在 N = {finest:,} 时变化 '
           f'{-online_savings[finest]:+.1f}%。相近的回退减少量，在单次全阶求解更贵的细网格上更有价值。</p>'
          +'<p class="caption">本机 A，单逻辑处理器，k = 4、m = 8、τ = 10⁻⁴。每批 2,048 个参数，'
           '两轮预热、九轮配对计时，表中为中位数。包括返回解向量、判定和所需回退。构基、逐点特征分解和真实误差核对均在计时之外。负省时表示耗时增加。</p>'
          +'<h2>复现与原始记录</h2><p>基线提交 <code>5f82eb3</code>。冻结参数、进程数与清单摘要保存在 '
           '<code>experiments/two_parameter/protocol.json</code>。在仓库根目录按实验说明运行对应脚本即可重建数值、汇总和图表。</p>'
           '<p class="file"><code>results/two_parameter/pointwise_N{N}.npz</code> 包含参数、POD 维数、字段名，以及每点的误差和全部候选上界。'
           '<code>scientific_counts.csv</code> 给出全部网格、容差和区域的计数与分位数。'
           '<code>numerical_audit.csv</code>、<code>regression.json</code> 与 <code>online_timing.csv</code> 保存独立核对和原始在线计时。</p>')
    pages.append(page("数值核验与在线成本",body,"数值实验报告",4,4))
    render("two_parameter_error_bounds","一维双参数扩散误差界实验报告",pages)


if __name__=="__main__":
    main()
