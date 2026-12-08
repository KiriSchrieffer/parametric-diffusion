"""Render the Chinese wired two-host benchmark report from measured job records."""

import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_layout import COLORS, OUT, np, page, plt, render, rows, svg_image, table

MODES = ("A","B","AB")
NAMES = {"A":"270K Plus","B":"285HX","AB":"双机"}


def elapsed_plot(trials, counts):
    fig, axes = plt.subplots(1,3,figsize=(8.4,2.0))
    for ax,size in zip(axes,counts):
        for j,mode in enumerate(MODES):
            times = np.array([float(r["elapsed_s"]) for r in trials if int(r["count"])==size and r["mode"]==mode])
            median = np.median(times)
            ax.barh(2-j,median,color=COLORS[mode],height=.42)
            ax.text(median,2-j,f"  {median:.1f}",va="center",fontsize=8)
        ax.set_yticks([2,1,0],["A","B","A+B"])
        ax.set_xlim(0,max(float(r["elapsed_s"]) for r in trials if int(r["count"])==size)*1.32)
        ax.set_title(f"{size:,} 个参数",fontsize=10)
        ax.set_xlabel("端到端耗时（秒）")
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=.33)
    return svg_image(fig,"三档规模下三种运行方式的耗时中位数")


def median(data,key):
    return float(np.median([float(d[key]) for d in data]))


def order_label(size,counts,rotation):
    start=(counts.index(size)+1+rotation)%3
    return " → ".join(MODES[(start+j)%3].replace("AB","双机") for j in range(3))


def main():
    stats = rows("performance_summary.csv")
    trials = rows("timing_trials.csv")
    dispatch = rows("dual_dispatch.csv")
    integrity = rows("run_integrity.csv")
    counts = [int(r["count"]) for r in stats]
    full = counts[-1]
    top = stats[-1]
    winning = int(top["paired_wins"])
    saving = float(top["A_median_s"])-float(top["AB_median_s"])
    order_rows = [r for r in integrity if r["cohort"]=="order"]
    complete = len(order_rows)==18
    order_note = "这三个离散规模只能定位主实验中首次观察到收益的档位。"
    if complete:
        extra_wins=[]
        for size in counts:
            wins=0
            for repeat in (1,2):
                cell={r["mode"]:float(r["elapsed_s"]) for r in order_rows
                      if int(r["count"])==size and int(r["repeat"])==repeat}
                wins+=int(cell["AB"]<min(cell["A"],cell["B"]))
            extra_wins.append(wins)
        order_note=(f'另两轮换序后，三档分别有 {extra_wins[0]}、{extra_wins[1]}、{extra_wins[2]} 轮双机胜出。'
                    '远端就绪时间会改变同一规模的快慢排序。')
    main_trials = [r for r in integrity if r["cohort"]=="run"]
    raw_equal = sum(r["same_raw"]=="True" for r in main_trials)
    pages = []
    result_table = []
    for r in stats:
        measured=[]
        for m in MODES:
            q1,q3=float(r[f"{m}_q25_s"]),float(r[f"{m}_q75_s"])
            measured.append(f'{float(r[f"{m}_median_s"]):.2f}<br><small>{q1:.2f}–{q3:.2f}</small>')
        result_table.append([f'{int(r["count"]):,}',*measured,
                             f'{float(r["speed_vs_best"]):.3f}×',f'{100*float(r["saving_fraction"]):+.2f}%',
                             f'{r["paired_wins"]} / 5'])
    body=(f'<p class="lead">对 {full:,} 个参数完成同一轮误差界审计，270K Plus 单机用时 '
          f'{float(top["A_median_s"]):.2f} 秒，285HX 单机 {float(top["B_median_s"]):.2f} 秒，双机 '
          f'<b>{float(top["AB_median_s"]):.2f} 秒</b>。相对最快单机每轮省下 {saving:.2f} 秒，'
          f'加速 {float(top["speed_vs_best"]):.2f} 倍。</p><h2>固定总工作量的三组比较</h2>'
          +elapsed_plot(trials,counts)+
          '<p class="caption">各图横轴单位相同，范围随规模调整。每根柱为 5 次实测中位数，A 和 B 均使用各自的 24 进程配置。</p>'
          +table(["参数数","A · 秒","B · 秒","双机 · 秒","对最快单机","省时比例","双机胜出"],result_table)
          +'<p class="caption">耗时格的上行为中位数，下行为第 25 至第 75 百分位数。胜出要求双机在同一轮同时快于 A 和 B。</p>'
          +f'<p>在 {counts[0]:,} 和 {counts[1]:,} 个参数时，270K Plus 单机中位数最短。'
           f'{full:,} 是主实验首次观察到双机净收益的规模，{winning} 轮均快于各自轮次的两台单机。'
           f'{order_note}</p>'
          +f'<h2>比较的数值工作相同</h2><p>每个参数在三张网格上分别做全阶求解、低阶特征分解和误差界核对。'
           f'最大档共有 {3*full:,} 个网格－参数组合。45 轮中，{raw_equal} 轮的完整浮点输出与对应规模的参考文件逐位一致。'
           '三个规模的公共参数前缀也逐位吻合。</p>')
    pages.append(page("直连双机的端到端效率",body,"双机性能报告",1,4))
    hosts=[json.loads((OUT/f"host_{m}.json").read_text(encoding="utf-8-sig")) for m in ("A","B")]
    calib=rows("calibration.csv")
    rates={(r["node"],int(r["workers"])):float(r["triplets_per_s"]) for r in calib}
    free_gib = {node:min(float(r[f"{node}_min_available_bytes"]) for r in trials
                         if r[f"{node}_min_available_bytes"])/1024**3 for node in ("A","B")}
    calibration_table=table(["并行进程数","A · 参数/秒","B · 参数/秒"],
                            [[p,f'{rates["A",p]:.2f}',f'{rates["B",p]:.2f}'] for p in (1,8,16,24)])
    link=rows("link_measurement.csv")[0]
    body=('<h2>两台实测主机</h2>'+table(["配置","本机 A","MS-02U · B"],[
            ["处理器","Intel Core Ultra 7 270K Plus","Intel Core Ultra 9 285HX"],
            ["核心 / 线程","24 / 24","24 / 24"],
            ["物理内存",*[f'{float(h["ram_bytes"])/1024**3:.0f} GiB DDR5' for h in hosts]],
            ["内存配置速率（固件读数）",*[str(h["configured_ram_mhz"][0]) for h in hosts]],
            ["Windows 11 版本",*[h["os_version"] for h in hosts]],
            ["电源方案 / 有线协商","平衡 / 2.5 Gb/s","平衡 / 2.5 Gb/s"]])
          +'<p>两机使用同一份 Windows x64 便携运行时，Python 3.12.10、NumPy 2.3.5、SciPy 1.17.0。'
           '每个进程只用一个数值库线程。预实验对独立参数先预热，再为每档进程数持续测量约 15 秒。</p>'
          +'<h2>用实测吞吐选择单机配置</h2>'+calibration_table
          +f'<p class="caption">一个参数包含 N = 1,024、4,096、16,384 三次网格审计。正式运行记录到的最低系统可用内存为 A '
           f'{free_gib["A"]:.1f} GiB、B {free_gib["B"]:.1f} GiB。</p>'
          +'<h2>计时边界与有线链路</h2><p>从发起机启动实验子进程前开始计时，直到进程退出。'
           '包含公共 POD 与锚点预计算、进程池启动、计算、结果排序写盘及校验。B 单机在 B 本地落盘并停止计时，之后再归档到 A。'
           '双机由 A 发起，向 B 发公共状态、分块调度和返回数值的开销均计入。</p>'
          +f'<p>有线地址绑定的 SSH/SCP 往返传输 {int(link["bytes"])/1e6:.2f} MB 文件，回传后 SHA-256 一致。'
           f'上传 {float(link["up_s"]):.3f} 秒（{float(link["up_MBps"]):.1f} MB/s），下载 '
           f'{float(link["down_s"]):.3f} 秒（{float(link["down_MBps"]):.1f} MB/s）。这些值包含连接启动，单位采用十进制。</p>')
    pages.append(page("硬件、负载与计时口径",body,"双机性能报告",2,4))
    traces=[r for r in dispatch if r["cohort"]=="run"]
    trace_rows=[]
    for count in counts:
        section=[r for r in traces if int(r["count"])==count]
        trace_rows.append([f"{count:,}",f'{median(section,"first_A_s"):.1f}',f'{median(section,"first_B_s"):.1f}',
            f'{median(section,"B_blocks"):.0f}',f'{100*median(section,"B_weighted_fraction"):.1f}%',
            f'{median(section,"tx_bytes")/1e6:.2f} / {median(section,"rx_bytes")/1e6:.2f}'])
    phase_rows=[]
    for m in MODES:
        group=[r for r in trials if r["mode"]==m and int(r["count"])==full]
        phase_rows.append([NAMES[m],f'{median(group,"setup_s"):.2f}',f'{median(group,"dispatch_s"):.2f}',
                           f'{median(group,"write_verify_s"):.2f}',f'{median(group,"elapsed_s"):.2f}'])
    body=('<h2>第二台机器何时交回第一块结果</h2>'
          +table(["参数数","A 首块 · s","B 首块 · s","B 完成块数","B 加权工作量","A 发 / 收 · MB"],trace_rows)
          +'<p class="caption">均为首批五轮的中位数。首块时间从主任务进入计算程序起算。工作量权重采用校准时各网格的每点耗时。'
           '传输量计 SSH 应用层数据和分帧，不含以太网与 SSH 协议头。</p>'
          +'<p>每个活跃进程先得到一块，后续按完成顺序领取。前两档中，B 每轮只完成最初分配的 24 块，因为在这些结果抵达时，A 已领完其余任务。'
           '最大档有更多块可继续领取，B 承担约三成加权工作量。收齐逐点数据是双机计时的终点。</p>'
          +'<h2>最大规模的一轮时间花在哪里</h2>'
          +table(["运行方式","公共准备 · s","调度与计算 · s","写盘核验 · s","端到端 · s"],phase_rows)
          +f'<p>最大档的双机吞吐达到两台单机实测吞吐之和的 {100*float(top["throughput_fraction_of_solo_sum"]):.1f}%。'
           '各阶段取各自中位数，端到端另含解释器启动及退出。双机的调度与计算阶段已包含工作进程启动、通信、排队和收尾。</p>'
          +'<h2>补测中的分段记录</h2>')
    phase_trace=[r for r in dispatch if r["cohort"]=="order" and r["ready_ack_at_s"]]
    if complete:
        phases=[]
        for count in counts:
            section=[r for r in phase_trace if int(r["count"])==count]
            phases.append([f"{count:,}",f'{median(section,"state_sent_at_s"):.2f}',
                           f'{median(section,"ready_ack_at_s"):.2f}',f'{median(section,"peer_state_receive_s"):.2f}',
                           f'{median(section,"first_result_at_s"):.2f}'])
        body+=table(["参数数","发完公共状态 · s","收到就绪确认 · s","B 读取状态用时 · s","B 首块到达 · s"],phases)
        body+='<p class="caption">两轮换序补测的中位数。发送、确认和首块按 A 启动远端执行线程起算。B 读取状态是 B 自己的持续时间，两端均使用单调时钟。</p>'
        middle=sorted((r for r in phase_trace if int(r["count"])==counts[1]),key=lambda r:int(r["repeat"]))
        body+=(f'<p>在 {counts[1]:,} 个参数的两次补测中，B 的就绪确认分别在 '
               f'{float(middle[0]["ready_ack_at_s"]):.2f} 和 {float(middle[1]["ready_ack_at_s"]):.2f} 秒到达，'
               f'对应双机总耗时 {float(middle[0]["total_s"]):.2f} 和 {float(middle[1]["total_s"]):.2f} 秒。</p>')
        if (OUT/"idle_transport.csv").is_file():
            idle=rows("idle_transport.csv")
            body+=f'<p>另外用相同 SSH 数据通道传同一份 {float(idle[0]["state_bytes"])/1e6:.2f} MB 公共状态，工作进程池保持空闲。'
            body+=f'三次试验中，发送完毕的中位数为 {median(idle,"state_sent_at_s"):.2f} 秒，收到就绪确认需 {median(idle,"ready_ack_at_s"):.2f} 秒。'
            body+='这项测量用于辨别并发负载下的启动代价。</p>'
    else:
        body+='<p>在变更三种运行方式出场顺序的复测中，记录远端状态发送、就绪应答与首块到达的分段时间。</p>'
    body+='<p class="note">整机结果对应本次 Windows 版本、内存配置、平衡电源方案与 SSH 调度实现。没有采集封装功率、温度或网口逐包时序。</p>'
    pages.append(page("工作分配与启动延迟",body,"双机性能报告",3,4))
    matrix=[]
    for count in counts:
        for i in range(1,6):
            v={r["mode"]:float(r["elapsed_s"]) for r in trials if int(r["count"])==count and int(r["repeat"])==i}
            matrix.append([f"{count:,}" if i==1 else "",i,*[f"{v[m]:.2f}" for m in MODES],
                           f'{min(v["A"],v["B"])-v["AB"]:+.2f}'])
    body=('<div class="compact"><h2>主实验五轮原始墙钟时间</h2>'
          +table(["参数数","轮次","A · s","B · s","双机 · s","相对最快单机省时 · s"],matrix)
          +'<p>首批轮换了三个规模的先后顺序。同一规模内，调度代码使五轮保持相同的运行方式顺序。'
           '补测在稍后的时段采用另外两种循环顺序，沿用相同的数值负载、进程数和分块规则。顺序和运行时段同时变化。</p>')
    if complete:
        extra=[]
        wins=[]
        for count in counts:
            won=0
            for rotation in (1,2):
                val={r["mode"]:float(r["elapsed_s"]) for r in order_rows if int(r["count"])==count and int(r["repeat"])==rotation}
                won+=int(val["AB"] < min(val["A"],val["B"]))
                extra.append([f"{count:,}",order_label(count,counts,rotation),
                              *[f"{val[m]:.2f}" for m in MODES],f'{min(val["A"],val["B"])-val["AB"]:+.2f}'])
            wins.append(f"{won}/2")
        body+='<h2>另外两种出场顺序</h2>'+table(["参数数","运行顺序","A · s","B · s","双机 · s","省时 · s"],extra)
        same=sum(r["same_raw"]=="True" for r in order_rows)
        body+=f'<p class="caption">三档规模从小到大，补测中双机快于两台单机的轮数分别为 {"、".join(wins)}。'
        body+=f'18 次补测中 {same} 次数值逐位一致。省时为同轮较快单机的耗时减去双机耗时。</p>'
    body+='</div><p class="file"><code>results/two_parameter/timing_trials.csv</code> 保存 45 次原始计时，<code>batch_records.jsonl.gz</code> 保存分块、校验和系统采样记录。<code>dual_dispatch.csv</code> 可核对每轮的工作分配。</p>'
    pages.append(page("逐轮结果与顺序核对",body,"双机性能报告",4,4))
    render("two_host_efficiency","直连双机运行效率实验报告",pages)


if __name__=="__main__":
    main()
