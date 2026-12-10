import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "paper", "figs")

LANGS = {
    "zh": dict(font="SimHei", minus=False),
    "en": dict(font="DejaVu Sans", minus=True),
}


def setup(lang):
    cfg = LANGS[lang]
    plt.rcParams["font.family"] = cfg["font"]
    plt.rcParams["axes.unicode_minus"] = cfg["minus"]
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["font.size"] = 9
    os.makedirs(os.path.join(OUT, lang), exist_ok=True)


def save(lang, name):
    p = os.path.join(OUT, lang, name + ".png")
    plt.savefig(p)
    plt.close()
    print("wrote", p)


def metrics(rel):
    rows = []
    with open(os.path.join(RUNS, rel, "metrics.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def report(rel):
    with open(os.path.join(RUNS, rel, "report.json"), encoding="utf-8") as f:
        return json.load(f)


def ppl(rel):
    return report(rel)["val_ppl"]


def series(rel, key):
    rows = metrics(rel)
    return [r["step"] for r in rows], [r[key] for r in rows]


# ---------------------------------------------------------------- fig1
def fig_operator(lang):
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)

    def box(x, y, w, h, text, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, lw=1.0, color="#444444"))

    t = (lambda a, b: a if zh else b)
    box(0.2, 2.0, 1.1, 0.9, t("$x_t$", "$x_t$"), "#eeeeee", "#666666")
    box(1.9, 3.3, 2.3, 0.9, t("路由投影 $x_tW_r$", "router $x_tW_r$"), "#dce9f7", "#3b6ea5")
    box(1.9, 1.9, 2.3, 0.9, t("膜积分 $v_t=\\lambda v_{t-1}+i_t$", "membrane $v_t$"), "#dce9f7", "#3b6ea5")
    box(1.9, 0.5, 2.3, 0.9, t("离散发射 $a_t\\neq0$", "discrete fire $a_t\\neq0$"), "#f7e2dc", "#a5503b")
    box(5.0, 3.3, 2.6, 0.9, t("ANN：权重块 $W_{(b)}$", "ANN: weight blocks $W_{(b)}$"), "#e3f1e0", "#3f7a3b")
    box(5.0, 1.6, 2.6, 1.1, t("只算发射块\n(块稀疏 GEMM)", "fired blocks only\n(block-sparse GEMM)"),
        "#f7e2dc", "#a5503b")
    box(8.3, 2.0, 1.4, 0.9, t("$x_t+\\hat y_t$", "$x_t+\\hat y_t$"), "#eeeeee", "#666666")

    arrow(1.3, 2.6, 1.9, 3.7)
    arrow(1.3, 2.4, 1.9, 2.3)
    arrow(3.05, 3.3, 3.05, 2.8)
    arrow(3.05, 1.9, 3.05, 1.4)
    arrow(4.2, 3.7, 5.0, 3.7)
    arrow(4.2, 1.0, 5.0, 2.1)
    arrow(7.6, 3.7, 7.9, 2.6)
    arrow(7.6, 2.1, 8.3, 2.4)
    # residual trunk routed below the boxes
    ax.plot([0.75, 0.75, 9.0, 9.0], [2.0, 0.15, 0.15, 2.0], ls="--", lw=1.0, color="#777777")
    ax.text(4.8, 0.22, t("残差主干", "residual trunk"), fontsize=7.5, color="#777777", ha="center")

    ax.text(0.2, 4.6, t("SNN 侧：决定发不发（离散时序）", "SNN side: decides whether to emit (discrete time)"),
            fontsize=9, color="#a5503b")
    ax.text(5.0, 4.6, t("ANN 侧：决定权重怎么学", "ANN side: learns the weights"),
            fontsize=9, color="#3f7a3b")
    ax.text(5.0, 0.9, t("未发射块：整块跳过，字节一次不读", "silent block: skipped, bytes never read"),
            fontsize=8, color="#555555")
    save(lang, "fig1_operator")


# ---------------------------------------------------------------- fig2
def fig_rho_pin(lang):
    zh = lang == "zh"
    arms = [
        (r"weu_sweep\k_f16k", 0.5, t_zh("饱和任务 smoke, 6k 步, ρ*=0.5", "saturated smoke, 6k steps, rho*=0.5") if zh else "saturated smoke, 6k, rho*=0.5"),
        (r"weu_sweep\k_r40c6k", 0.4, "smoke, 6k, rho*=0.4+cap" if not zh else "饱和任务 smoke, 6k, ρ*=0.4+cap"),
        (r"weu_zh\z_f506kc_l3", 0.5, "zh 开放语料, 6k, ρ*=0.5+cap+lr3e-4" if zh else "zh open corpus, 6k, rho*=0.5+cap+lr3e-4"),
    ]
    plt.figure(figsize=(6.4, 3.4))
    for rel, target, label in arms:
        x, y = series(rel, "weu_fire_mean")
        plt.plot(x, y, lw=1.3, label=label)
        plt.axhline(target, ls=":", lw=0.8, color="gray")
    plt.xlabel("step" if not zh else "训练步")
    plt.ylabel("实测发射率 fire_mean" if zh else "measured firing ratio")
    plt.ylim(0.3, 1.05)
    plt.legend(fontsize=7.5, loc="upper right")
    plt.title("ρ* 定点：发射率被钉在目标值" if zh else "rho* fixed point: firing ratio pinned at target")
    save(lang, "fig2_rho_pin")


def t_zh(a, b):
    return a


# ---------------------------------------------------------------- fig3
def fig_quality_rho(lang):
    zh = lang == "zh"
    nocap2k = [(0.35, ppl(r"weu_sweep\k_r35")), (0.40, ppl(r"weu_sweep\k_r40")),
               (0.50, ppl(r"weu_sweep\k_f1")), (0.60, ppl(r"weu_sweep\k_r60")),
               (0.70, ppl(r"weu_sweep\k_r70"))]
    cap2k = [(0.40, ppl(r"weu_sweep\k_r40c"))]
    cap6k = [(0.40, ppl(r"weu_sweep\k_r40c6k")), (0.50, ppl(r"weu_sweep\k_f16k"))]
    d2 = ppl(r"weu_sweep\k_a_dense")
    d6 = ppl(r"weu_sweep\k_a_dense6k")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, zoom in zip(axes, (False, True)):
        ax.plot([p[0] for p in nocap2k], [p[1] for p in nocap2k], "o--", color="#a5503b",
                label="2000 步, 无 cap" if zh else "2000 steps, no cap")
        ax.plot([p[0] for p in cap2k], [p[1] for p in cap2k], "D", color="#d08a2c", ms=7,
                label="2000 步, cap=0.6" if zh else "2000 steps, cap=0.6")
        ax.plot([p[0] for p in cap6k], [p[1] for p in cap6k], "s-", color="#3b6ea5",
                label="6000 步, cap=0.6" if zh else "6000 steps, cap=0.6")
        ax.axhline(d2, ls=":", color="gray", lw=0.9)
        ax.axhline(d6, ls="--", color="black", lw=0.9)
        ax.set_xlabel("目标发射率 ρ*" if zh else "target rho*")
        if zoom:
            ax.set_ylim(1.160, 1.168)
            ax.set_title("放大：ρ*≥0.5 区间" if zh else "zoom: rho*>=0.5")
            ax.text(0.52, d6 + 0.0004, "dense 6k" , fontsize=7)
        else:
            ax.set_yscale("log")
            ax.set_ylabel("验证 ppl（对数轴）" if zh else "val ppl (log)")
            ax.set_title("全程：低 ρ 无 cap 发散" if zh else "full range: low rho diverges w/o cap")
            for x, y in nocap2k[:2]:
                ax.annotate("发散" if zh else "diverged", (x, y), textcoords="offset points",
                            xytext=(5, 3), fontsize=7, color="#a5503b")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("饱和任务质量-发射率曲线" if zh else "Quality vs firing ratio on a saturated task",
                 fontsize=10)
    save(lang, "fig3_quality_rho")


# ---------------------------------------------------------------- fig4
def fig_capacity(lang):
    zh = lang == "zh"
    groups = [
        ("smoke 饱和\ndim384/L6" if zh else "smoke saturated\ndim384/L6",
         ppl(r"weu_sweep\k_a_dense6k"), ppl(r"weu_sweep\k_f16k")),
        ("zh 容量受限\ndim384/L6" if zh else "zh capacity-bound\ndim384/L6",
         ppl(r"weu_zh\z_a_dense6k"), ppl(r"weu_zh\z_f506kc_l3")),
        ("zh 容量受限\ndim512/L8" if zh else "zh capacity-bound\ndim512/L8",
         ppl(r"weu_sweep\b_dense512"), ppl(r"weu_zh\b_fire512c")),
    ]
    x = np.arange(len(groups))
    w = 0.35
    plt.figure(figsize=(6.2, 3.4))
    d = [g[1] for g in groups]
    f = [g[2] for g in groups]
    plt.bar(x - w / 2, d, w, label="dense", color="#888888")
    plt.bar(x + w / 2, f, w, label="fire (ρ*=0.5)" if zh else "fire (rho*=0.5)", color="#a5503b")
    plt.yscale("log")
    for i, (dd, ff) in enumerate(zip(d, f)):
        gap = np.log(ff / dd)
        plt.text(i, max(dd, ff) * 1.15, "+%.3f nats" % gap, ha="center", fontsize=8)
    plt.xticks(x, [g[0] for g in groups], fontsize=8)
    plt.ylabel("val ppl (log)")
    plt.legend(fontsize=8)
    plt.title("容量墙：发射率就是容量预算，墙随扩容加深" if zh
              else "Capacity wall: firing ratio is the capacity budget; wall deepens with scale")
    save(lang, "fig4_capacity_wall")


# ---------------------------------------------------------------- fig5
def fig_cpu(lang):
    zh = lang == "zh"
    labels = ["f32 dense", "f32 ρ0.5", "f32 ρ0.35", "i4 dense\n(AVX2)", "i4 ρ0.5\n(AVX2)", "i4 ρ0.35\n(AVX2)"]
    labels = [l.replace("ρ", "rho* ") if not zh else l for l in labels]
    M = [87.28, 53.80, 37.34, 25.74, 14.66, 11.39]
    L = [173.61, 96.07, 71.55, 49.04, 27.47, 20.45]
    x = np.arange(len(labels))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    ax.bar(x - w / 2, M, w, label="M 0.55B", color="#3b6ea5")
    ax.bar(x + w / 2, L, w, label="L 1.11B", color="#a5503b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=20)
    ax.set_ylabel("ms / token (B=1)")
    ax.legend(fontsize=8)
    ax.set_title("CPU decode 绝对时间" if zh else "CPU decode absolute time")
    ax2 = axes[1]
    for vals, name, c in ((M, "M 0.55B", "#3b6ea5"), (L, "L 1.11B", "#a5503b")):
        ax2.plot(x, [vals[0] / v for v in vals], "o-", color=c, label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7, rotation=20)
    ax2.set_ylabel("speedup vs f32 dense")
    ax2.axhline(1.0, ls=":", color="gray")
    ax2.legend(fontsize=8)
    ax2.set_title("相对 f32 dense 的加速" if zh else "speedup vs f32 dense")
    save(lang, "fig5_cpu_speed")


# ---------------------------------------------------------------- fig6
def fig_offload(lang):
    zh = lang == "zh"
    names = ["dense_pipe", "batched ρ0.35", "batched ρ0.5"]
    names = [n.replace("ρ", "rho* ") for n in names] if not zh else names
    vals = [532.2, 267.6, 664.1]
    xs = [1.00, 1.99, 0.80]
    plt.figure(figsize=(5.2, 3.2))
    bars = plt.bar(names, vals, color=["#888888", "#3f7a3b", "#a5503b"])
    for b, v, s in zip(bars, vals, xs):
        plt.text(b.get_x() + b.get_width() / 2, v + 12, "%.1f ms\nx%.2f" % (v, s),
                 ha="center", fontsize=8)
    plt.ylabel("ms / token (B=1)")
    plt.title("GPU offload（模型>显存，PCIe 6.7 GB/s）" if zh
              else "GPU offload (model > VRAM, PCIe 6.7 GB/s)")
    plt.text(0.02, 0.02, "ρ0.5 被 CPU 侧 gather 税吃穿（Python 实现）" if zh
             else "rho*0.5 eaten by CPU-side gather tax (Python impl.)",
             transform=plt.gca().transAxes, fontsize=7, color="#555555")
    save(lang, "fig6_offload")


# ---------------------------------------------------------------- fig7
def fig_gpu_cross(lang):
    zh = lang == "zh"
    dims = [512, 1024, 2048, 4096, 6144, 8192]
    s50 = [0.419, 0.454, 0.547, 0.755, 1.064, 1.231]
    s35 = [0.606, 0.614, 0.799, 1.079, 1.539, 1.781]
    e50 = [0.160, 0.092, 0.046, 0.070, 0.117, 0.159]
    plt.figure(figsize=(6.2, 3.4))
    plt.plot(dims, s50, "o-", color="#a5503b", label="ρ*=0.5 (CUDA Graph)" if zh else "rho*=0.5 (CUDA Graph)")
    plt.plot(dims, s35, "s-", color="#3b6ea5", label="ρ*=0.35 (CUDA Graph)" if zh else "rho*=0.35 (CUDA Graph)")
    plt.plot(dims, e50, "^--", color="#999999", label="ρ*=0.5 (eager)" if zh else "rho*=0.5 (eager)")
    plt.axhline(1.0, ls=":", color="black", lw=1.0)
    plt.text(520, 1.03, "盈亏线 x1.0" if zh else "break-even x1.0", fontsize=8)
    plt.xscale("log", base=2)
    plt.xticks(dims, [str(d) for d in dims])
    plt.xlabel("FFN dim（对数轴）" if zh else "FFN dim (log)")
    plt.ylabel("兑现率 = 加速比 / (1/ρ)" if zh else "realization = speedup / (1/rho)")
    plt.legend(fontsize=8)
    plt.title("GPU 常驻：dim≈5500~6100 起 ρ0.5 转正" if zh
              else "GPU-resident: rho*0.5 turns positive from dim~5500-6100")
    save(lang, "fig7_gpu_crossover")


# ---------------------------------------------------------------- fig8
def fig_1p5b(lang):
    zh = lang == "zh"
    names = ["dense\nlr 2e-4", "dense\nlr 1e-4", "fire ρ*=0.5\nlr 2e-4"]
    if not zh:
        names = ["dense\nlr 2e-4", "dense\nlr 1e-4", "fire rho*=0.5\nlr 2e-4"]
    vals = [1.7388, 1.5376, 1.4970]
    loss = [0.5547, 0.4309, 0.4012]
    plt.figure(figsize=(5.4, 3.3))
    bars = plt.bar(names, vals, color=["#bbbbbb", "#888888", "#a5503b"])
    for b, v, l in zip(bars, vals, loss):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, "ppl %.4f\n末 loss %.4f" % (v, l) if zh
                 else "ppl %.4f\nend loss %.4f" % (v, l), ha="center", fontsize=8)
    plt.ylim(1.3, 1.85)
    plt.ylabel("eval ppl (CTX=1024)")
    plt.title("Qwen2.5-1.5B 续训 3000 步：fire 与调优 dense 打平略优" if zh
              else "Qwen2.5-1.5B, 3000 steps: fire matches tuned dense (slightly better)")
    save(lang, "fig8_1p5b")


# ---------------------------------------------------------------- fig9
def fig_batch(lang):
    zh = lang == "zh"
    with open(os.path.join(RUNS, "weu_batch_graph2", "summary.json"), encoding="utf-8") as f:
        d = json.load(f)
    pick = [("dim4096_L4_b256_r35", "dim4096 b256 ρ0.35" if zh else "dim4096 b256 rho*0.35", "#3f7a3b"),
            ("dim1024_L8_b256_r35", "dim1024 b256 ρ0.35" if zh else "dim1024 b256 rho*0.35", "#3b6ea5"),
            ("dim4096_L4_b256_r50", "dim4096 b256 ρ0.5" if zh else "dim4096 b256 rho*0.5", "#a5503b"),
            ("dim1024_L8_b128_r35", "dim1024 b128 ρ0.35" if zh else "dim1024 b128 rho*0.35", "#999999")]
    plt.figure(figsize=(6.2, 3.4))
    for key, label, c in pick:
        rows = d[key]
        plt.plot([r["B"] for r in rows], [r["grouped_x"] for r in rows], "o-", color=c, label=label)
    plt.axhline(1.0, ls=":", color="black")
    plt.xscale("log", base=2)
    plt.xlabel("batch size B（对数轴）" if zh else "batch size B (log)")
    plt.ylabel("grouped / dense")
    plt.legend(fontsize=8)
    plt.title("B>1 批量路由：大块 + 低 ρ + 大批量才转正" if zh
              else "B>1 batch routing: profitable only with large blocks, low rho, large batch")
    save(lang, "fig9_batch")


# ---------------------------------------------------------------- fig10
def fig_delta(lang):
    zh = lang == "zh"
    plt.figure(figsize=(6.2, 3.3))
    for rel, label, c in ((r"weu_gpu\w_c_fire", "绝对 δ（钉底失控）" if zh else "absolute delta (pinned, loses control)", "#a5503b"),
                          (r"weu_gpu\w_d_rel", "相对 δ（锁定 ρ*）" if zh else "relative delta (locks rho*)", "#3b6ea5")):
        x, y = series(rel, "weu_fire_mean")
        plt.plot(x, y, "o-", color=c, label=label)
    plt.axhline(0.5, ls=":", color="black")
    plt.text(30, 0.52, "ρ*=0.5", fontsize=8)
    plt.xlabel("step" if not zh else "训练步")
    plt.ylabel("fire_mean")
    plt.legend(fontsize=8)
    plt.title("δ 相对化：把发射率从失控拉回定点" if zh
              else "delta relativization: pulls firing ratio back to the fixed point")
    save(lang, "fig10_delta_rel")


# ---------------------------------------------------------------- fig11
def fig_1p5b_curves(lang):
    zh = lang == "zh"
    with open(os.path.join(ROOT, "paper", "data_1p5b.json"), encoding="utf-8") as f:
        d = json.load(f)
    x = d["steps"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    ax.plot(x, d["fire3k_loss"], "-", color="#a5503b",
            label="fire ρ*=0.5, lr 2e-4" if zh else "fire rho*=0.5, lr 2e-4")
    ax.plot(x, d["dense2e4_loss"], "--", color="#888888", label="dense, lr 2e-4")
    ax.plot(x, d["dense1e4_loss"], "-", color="#3b6ea5", label="dense, lr 1e-4")
    ax.set_xlabel("step" if not zh else "训练步")
    ax.set_ylabel("train loss")
    ax.legend(fontsize=7.5)
    ax.set_title("训练 loss：dense@2e-4 漂到 0.55，fire 末值 0.40" if zh
                 else "train loss: dense@2e-4 drifts to 0.55, fire ends at 0.40")
    ax2 = axes[1]
    ax2.plot(x, d["fire3k_soft_fired"], "-", color="#a5503b",
             label="fire soft-fired" if not zh else "fire 实测发射率")
    ax2.plot(x, d["dense_soft_fired"], "--", color="#888888",
             label="dense (1.0)" if not zh else "dense（恒为 1.0）")
    ax2.axhline(0.5, ls=":", color="black")
    ax2.text(150, 0.52, "ρ*=0.5", fontsize=8)
    ax2.set_ylim(0.4, 1.08)
    ax2.set_xlabel("step" if not zh else "训练步")
    ax2.set_ylabel("soft-fired")
    ax2.legend(fontsize=7.5, loc="center right")
    ax2.set_title("1.5B 发射率轨迹跟随 τ 退火：0.5197→0.5008" if zh
                  else "firing-ratio trajectory on 1.5B follows tau annealing: 0.5197 to 0.5008")
    save(lang, "fig11_1p5b_curves")


FIGS = [fig_operator, fig_rho_pin, fig_quality_rho, fig_capacity, fig_cpu,
        fig_offload, fig_gpu_cross, fig_1p5b, fig_batch, fig_delta,
        fig_1p5b_curves]

if __name__ == "__main__":
    for lang in ("zh", "en"):
        setup(lang)
        for fn in FIGS:
            fn(lang)
