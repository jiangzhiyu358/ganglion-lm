"""WEU v2 修订核验：数值论证 v1 定稿公式的四个问题，并验证 v2 修正公式."""
import math

import torch

torch.manual_seed(0)

Delta, L, theta, beta, alpha = 0.5, 4, 0.6, 8.0, 1.0


def v1_event(h, th):
    e = torch.sign(h) * torch.round(h / Delta).clamp(-L, L) * (h.abs() >= th).float()
    m = torch.sigmoid(beta * e)
    return e, m


print("=" * 60)
print("P1 门控语义：原文称 'e_t=0 的位置 m_t->0, z_t=0'")
print("=" * 60)
h = torch.tensor([-2.0, -0.5, 0.0, 0.3, 1.7])
e, m = v1_event(h, torch.tensor(theta))
out = h + alpha * h * m
for hi, ei, mi, oi in zip(h, e, m, out):
    ratio = (oi / hi).item() if hi.item() != 0 else float("nan")
    tag = "静默" if ei.item() == 0 else "发放"
    print(f"  h={hi.item():+.2f} e={ei.item():+.0f} m={mi.item():.4f} "
          f"out={oi.item():+.3f} out/h={ratio:.3f} [{tag}]")
print(f"  -> 静默元素 m={m[e == 0].min().item():.4f} (sigma(0)=0.5, 并非 0)")
print(f"  -> 所有元素 out/y = 1+alpha*m ∈ [{(1+alpha*m.min()).item():.3f}, "
      f"{(1+alpha*m.max()).item():.3f}], 恒 >= 1: 只能放大, 不能抑制/切断")

print()
print("=" * 60)
print("P1 v2 修正：奇函数门 g = tanh(beta*e/L) * s, out = y*(1+alpha*g)")
print("=" * 60)
g = torch.tanh(beta * e / L) * (h.abs() >= theta).float()
out2 = h * (1 + alpha * g)
for hi, ei, gi, oi in zip(h, e, g, out2):
    print(f"  h={hi.item():+.2f} e={ei.item():+.0f} g={gi.item():+.4f} out={oi.item():+.3f}")
assert torch.allclose(out2[e == 0], h[e == 0]), "v2: 静默应恒等"
print("  -> e=0 时 out==y 精确成立（不发=不改变主轨）; 发放时可放大可抑制")

print()
print("=" * 60)
print("P2 反向真相：v1 公式 autograd 实际给出什么梯度")
print("=" * 60)
h = torch.randn(4096, requires_grad=True)
th = torch.tensor(theta, requires_grad=True)
bt = torch.tensor(beta, requires_grad=True)
e = torch.sign(h) * torch.round(h / Delta).clamp(-L, L) * (h.abs() >= th).float()
m = torch.sigmoid(bt * e)
m.sum().backward()
print(f"  torch {torch.__version__} 实测: d(sum m)/dh 全零 = "
      f"{(h.grad.abs().max().item() == 0)} (发放掩码本应覆盖 "
      f"{(h.detach().abs() >= theta).float().mean().item():.1%} 元素)")
print(f"  theta.grad = {th.grad}  -> 硬阈值 (|h|>=theta) 无梯度, "
      f"'可学习静默阈值' v1 未实现")
print(f"  beta.grad = {bt.grad.item():+.3f}  -> 事件轨唯一收到梯度的参数是 beta")
print("  -> 结论: 当前 PyTorch 里 round/trunc/sign 反向均为 0 (旧版 'round 透传梯度'")
print("     的隐式 STE 行为已在 1.x 后期移除, 2.x 实测为 0), v1 伪代码的事件轨")
print("     前向有值、反向死路, '梯度通畅, 不需要代理梯度' 的说法不成立")
assert h.grad.abs().max().item() == 0 and th.grad is None and bt.grad.abs().item() > 0
# 单独确认各算子反向
for op_name, op in [("round", lambda x: x.round()), ("trunc", lambda x: x.trunc()),
                     ("sign", lambda x: x.sign())]:
    x = torch.tensor([-1.3], requires_grad=True)
    op(x).backward()
    print(f"  torch.{op_name} 反向导数 = {x.grad.item():.0f}")

print()
print("=" * 60)
print("P2 v2 修正：显式 STE + 软阈值, theta 获得梯度")
print("=" * 60)
h = torch.randn(4096, requires_grad=True)
th = torch.tensor(theta, requires_grad=True)
gamma = 8.0
q = h / Delta
e_hard = q.round().clamp(-L, L)
e_ste = q + (e_hard - q).detach()          # 前向为整数, 反向为恒等
assert ((e_ste.detach() - e_hard).abs().max() < 1e-6)
assert (e_ste.detach().frac().abs().max() < 1e-6) and (e_ste.detach().abs().max() <= L)
s_soft = torch.sigmoid(gamma * (h.abs() - th))
g = torch.tanh(beta * e_ste / L) * s_soft
out = (h * (1 + alpha * g)).sum()
out.backward()
print(f"  h.grad 全部非零: {(h.grad.abs() > 0).all().item()}")
print(f"  theta.grad = {th.grad.item():+.4f}  (非零 -> theta 可学习)")
assert th.grad is not None and th.grad.abs().item() > 0

print()
print("=" * 60)
print("P3 何时发：v1 无状态 vs v2 膜电位积分+发放后重置")
print("=" * 60)
print("  常数输入 h=0.25 (低于阈值 theta=0.6), Delta=0.5, lambda=0.9:")
v = torch.zeros(1)
lam = torch.tensor(0.9)
theta = 0.6
trace = []
for t in range(1, 9):
    v = lam * v + 0.25
    if v.abs().item() >= theta:
        a = torch.sign(v) * (v.abs() / Delta).trunc()   # 发出电荷不超过膜电荷
        v = v - Delta * a
        trace.append(f"t={t} 发放 e={a.item():+.0f}")
    else:
        trace.append(f"t={t} 静默")
print("  " + " | ".join(trace[:4]))
print("  " + " | ".join(trace[4:]))
print("  -> v1 无状态: h=0.25<theta 永不发, 亚阈值信息被丢弃;")
print("     v2 积分轨: 亚阈值积累, 第 3 步越阈值发放, '何时发' 由状态决定")

# 时序核反向可学习性: lambda/theta/Delta 梯度
v = torch.zeros(1)
lam = torch.tensor(0.9, requires_grad=True)
th = torch.tensor(0.6, requires_grad=True)
dl = torch.tensor(0.5, requires_grad=True)
outs = []
for t in range(16):
    h_t = torch.randn(1) * 0.4
    v = lam.detach() * 0 + lam * v + h_t   # 保持 v 在图上
    s = torch.sigmoid(8.0 * (v.abs() - th))
    q = v / dl
    e_ste = q + (q.round().clamp(-L, L) - q).detach()
    g = torch.tanh(beta * e_ste / L) * s
    outs.append(h_t * (1 + alpha * g))
    v = v - dl * e_ste.detach() * (v.detach().abs() >= th.detach()).float()  # 发放重置
torch.stack(outs).sum().backward()
print(f"  16 步时序展开反传: lambda.grad={lam.grad.item():+.4f} "
      f"theta.grad={th.grad.item():+.4f} Delta.grad={dl.grad.item():+.4f} (均可学习)")

print()
print("全部断言通过: P1/P2/P3 问题成立, v2 修正公式按预期工作.")
