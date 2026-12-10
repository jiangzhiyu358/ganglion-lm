"""WEU v3 权重块前置发射版冒烟核验：发射语义、块稀疏真跳过、梯度流、控制器."""
import torch
import torch.nn.functional as F

torch.manual_seed(0)

B, G = 8, 16
D = H = B * G          # 残差主干要求 H == D（H≠D 时需输出投影，见文档 5.2）
L, beta = 3, 8.0
Delta = torch.full((B,), 1.0)          # 控制器设定，不走梯度

W_blocks = [(torch.randn(D, G) * 0.3).requires_grad_(True) for _ in range(B)]
b_blocks = [torch.zeros(G, requires_grad=True) for _ in range(B)]
W_r = (torch.randn(D, B) * 0.3).requires_grad_(True)
b_r = torch.zeros(B, requires_grad=True)
lam_logit = torch.zeros(B, requires_grad=True)   # lam = sigmoid(0) = 0.5
alpha = torch.tensor(1.0, requires_grad=True)


def weu3_step(x, v, eps=0.0, collect=None):
    lam = torch.sigmoid(lam_logit)
    i = x @ W_r + b_r
    v = lam * v + i
    q = v / Delta
    a_hard = q.trunc().clamp(-L, L)
    fire_hard = a_hard != 0
    # 决定一：发射 <=> |v| >= Delta（阈值与量子合一）
    assert torch.equal(fire_hard, v.abs() >= Delta)
    fire = fire_hard
    if eps > 0:
        explore = (torch.rand(fire.shape) < eps) & ~fire
        a_hard = torch.where(explore, torch.sign(v) + (v == 0).float(), a_hard)
        fire = fire | explore
    a_ste = q + (a_hard - q).detach()            # 显式 STE
    g = alpha * torch.tanh(beta * a_ste / L)
    v_next = v - Delta * a_hard                  # 发射后重置
    y = torch.zeros(x.shape[0], H)
    for b in range(B):
        idx = fire[:, b].nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue                             # 未发射块：不进计算图
        u = F.silu(x[idx] @ W_blocks[b] + b_blocks[b])
        y[idx, b * G:(b + 1) * G] = g[idx, b:b + 1] * u
        if collect is not None:
            collect.add(b)
    return x + y, v_next, fire


print("== 1. 弱输入全静默：零块被计算，输出 == 残差 ==")
with torch.no_grad():
    v = torch.zeros(2, B)
    fired = set()
    out = None
    for t in range(8):
        x = 0.02 * torch.randn(2, D)
        out, v, _ = weu3_step(x, v, collect=fired)
assert not fired and torch.allclose(out, x), "弱输入下应零发射且 out==x"
print(f"   8 步内被计算的块数 = {len(fired)}/{B}, out==x 精确成立（发射即计算，不发不算）")

print("== 2. 发射后重置：膜电位长程有界 ==")
with torch.no_grad():
    v = torch.zeros(4, B)
    vmax = 0.0
    for t in range(200):
        x = torch.randn(4, D)
        _, v, _ = weu3_step(x, v)
        vmax = max(vmax, v.abs().max().item())
print(f"   200 步随机输入后 max|v| = {vmax:.2f}（有界，未发散）")
assert vmax < 20

print("== 3. 梯度流：W_r/alpha/lam 可学；发射块有梯度、死块无 ==")
with torch.no_grad():
    W_r[:, 0] = 0.0        # 人为制造死块 0：路由电流恒 0，永不发射
v = torch.zeros(4, B)
outs = []
fired = set()
for t in range(16):
    x = torch.randn(4, D)
    o, v, _ = weu3_step(x, v, collect=fired)
    outs.append(o)
torch.stack(outs).sum().backward()
assert W_r.grad.abs().sum() > 0, "W_r 应经 STE 收到梯度"
assert alpha.grad.abs() > 0
assert lam_logit.grad.abs().sum() > 0
n_grad = sum(1 for b in range(B) if W_blocks[b].grad is not None)
assert W_blocks[0].grad is None, "死块不应收到任务梯度（MoE 同构）"
assert n_grad >= 1
print(f"   W_r/alpha/lam 梯度非零；{n_grad}/{B} 个块收到任务梯度；死块 0 梯度为 None（需探索/均衡兜底）")

print("== 4. ε-探索：死块经强制发射获得梯度 ==")
for p in [W_r, alpha, lam_logit] + W_blocks + b_blocks:
    if p.grad is not None:
        p.grad = None
v = torch.zeros(4, B)
outs = []
fired = set()
for t in range(16):
    x = torch.randn(4, D)
    o, v, _ = weu3_step(x, v, eps=0.3, collect=fired)
    outs.append(o)
torch.stack(outs).sum().backward()
assert 0 in fired and W_blocks[0].grad is not None, "探索应让死块进入计算图"
print(f"   eps=0.3 下死块 0 被强制发射并获得梯度（探索机制有效）")

print("== 5. Δ 控制器：发射率锁定到 rho* ==")


def run_controller(rho_target, steps=300, K=10):
    Dc = torch.full((B,), 1.0)
    rho_hat = torch.full((B,), 0.5)
    v = torch.zeros(8, B)
    rates = []
    with torch.no_grad():
        for t in range(steps):
            x = torch.randn(8, D)
            lam = torch.sigmoid(lam_logit)
            v = lam * v + x @ W_r + b_r
            a = (v / Dc).trunc().clamp(-L, L)
            fire = (a != 0).float()
            v = v - Dc * a
            rates.append(fire.mean().item())
            if (t + 1) % K == 0:
                rho_hat = 0.7 * rho_hat + 0.3 * fire.mean(dim=0)
                Dc *= (rho_hat / rho_target).clamp(0.9, 1.1)
                Dc.clamp_(0.05, 20.0)
    return sum(rates[-100:]) / 100


for target in (0.5, 0.25):
    r = run_controller(target)
    print(f"   rho*={target}: 末段 100 步平均发射率 = {r:.3f}")
    assert abs(r - target) < 0.15, "控制器未把发射率拉回目标"

print()
print("全部断言通过：v3 前置发射结构按设计文档第十节的四条决定工作。")
