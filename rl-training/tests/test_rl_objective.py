"""Offline tests for rl-training/rl_objective.py (RL_training.md Section 11 checks). CPU, seconds:
python rl-training/tests/test_rl_objective.py"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import rl_objective as O  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM  # noqa: E402

PAD, BOS, MASK, V = 0, 2, 4, 8192
CFG = DLMConfig.from_preset("tiny", vocab_size=V, seq_len=64, pad_id=PAD, mask_id=MASK)


def near(a, b, tol=1e-6):
    return abs(float(a.detach() if hasattr(a, "detach") else a) - float(b)) <= tol


# ---------------------------------------------------------------- advantages
adv = O.group_advantages([1.0, 0.5, 0.0, 1.0])
check([round(x, 6) for x in adv] == [0.375, -0.125, -0.625, 0.375], f"doc example advantages {adv}")
check(near(sum(adv), 0.0), "advantages sum to zero in a group")
check(O.group_advantages([0.3, 0.3, 0.3]) == [0.0, 0.0, 0.0], "all-equal rewards -> zero advantages")
check(O.group_advantages([0.9]) == [0.0], "G=1 -> zero advantage")
perm = [2, 0, 3, 1]
r = [1.0, 0.5, 0.0, 1.0]
a1, a2 = O.group_advantages(r), O.group_advantages([r[i] for i in perm])
check(all(near(a2[k], a1[perm[k]]) for k in range(4)), "advantage of a response is independent of row order")
check(O.group_advantages([]) == [], "empty group")

# ---------------------------------------------------------------- scoring views
B, L, Pn = 3, 20, 8
full = torch.randint(10, 100, (B, L))
full[:, 0] = BOS
full[:, 1] = 5  # <|user|>
canvas = torch.zeros(B, L, dtype=torch.bool)
canvas[:, Pn:] = True
zero = torch.zeros(B, L, dtype=torch.bool)
am = torch.ones(B, L, dtype=torch.bool)
view = O.make_scoring_view(full, canvas, zero, am, MASK)
check(bool((view[:, Pn:] == MASK).all()) and torch.equal(view[:, :Pn], full[:, :Pn]), "all response positions masked, prompt untouched")
check(torch.equal(full, full.clone()) and not bool((full[:, Pn:] == MASK).any()), "the original ids are not modified")
drop0 = O.prompt_drop_mask(full, Pn, 0.0, [BOS, 5])
check(not bool(drop0.any()), "prompt_mask_probability=0 masks no prompt position")
gen_a, gen_b = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
dropA = O.prompt_drop_mask(full, Pn, 0.5, [BOS, 5], gen_a)
dropB = O.prompt_drop_mask(full, Pn, 0.5, [BOS, 5], gen_b)
check(torch.equal(dropA, dropB) and bool(dropA.any()), "prompt corruption is reproducible from the generator")
check(not bool(dropA[:, :2].any()), "[BOS] and chat markers are never corrupted")
check(not bool(dropA[:, Pn:].any()), "prompt corruption never touches the response canvas")
v2 = O.make_scoring_view(full, canvas, dropA, am, MASK)
check(bool((v2[:, Pn:] == MASK).all()) and bool((v2[dropA] == MASK).all()), "corrupted prompt positions and the canvas are [MASK]")
try:
    O.make_scoring_view(full, canvas, canvas.clone(), am, MASK)
    check(False, "overlapping prompt_drop / canvas must be rejected")
except AssertionError:
    check(True)
padded_am = am.clone()
padded_am[:, -2:] = False
try:
    O.make_scoring_view(full, canvas, zero, padded_am, MASK)
    check(False, "masking padding must be rejected")
except AssertionError:
    check(True)

# ---------------------------------------------------------------- scoring contract
loss_mask = canvas.clone()
loss_mask[:, -3:] = False
try:
    O.check_scoring_contract(full, full, loss_mask, MASK, PAD)  # targets visible in the input
    check(False, "visible targets must be rejected")
except ValueError:
    check(True)
tgt = full.clone()
O.check_scoring_contract(view, tgt, loss_mask, MASK, PAD)
tgt_bad = tgt.clone()
tgt_bad[0, Pn] = MASK
try:
    O.check_scoring_contract(view, tgt_bad, loss_mask, MASK, PAD)
    check(False, "a [MASK] target must be rejected")
except ValueError:
    check(True)


# ---------------------------------------------------------------- alignment: same position, no shift
class ScriptedLogits(nn.Module):
    """logits[b, i] peaks at token table[i]: if scoring is aligned, target == table[i] gets log-prob ~0 at position i."""

    def __init__(self, table):
        super().__init__()
        self.table = table
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, ids, attention_mask=None):
        b, l = ids.shape
        out = torch.zeros(b, l, V)
        for i in range(l):
            out[:, i, self.table[i]] = 30.0
        return out + 0 * self.p


table = [int(t) for t in torch.randint(10, 100, (L,))]
for i in range(1, L):  # no two neighbours equal (incl. the roll's wrap-around), else a shifted target is still "right" (flaky)
    while table[i] == table[i - 1] or (i == L - 1 and table[i] == table[0]):
        table[i] = 10 + (table[i] - 9) % 90
sm = ScriptedLogits(table)
aligned = torch.tensor([table] * B)
lp = O.selected_token_logps(sm, view, am, aligned, loss_mask)
check(bool((lp[loss_mask].abs() < 1e-3).all()), "target at its own index gets log-prob ~0 (same-position scoring)")
shifted = torch.roll(aligned, 1, dims=1)
lp_s = O.selected_token_logps(sm, view, am, shifted, loss_mask)
check(bool((lp_s[loss_mask] < -20).all()), "a one-position shift would be heavily penalised: no AR shift is used")
check(bool((lp[~loss_mask] == 0).all()), "unselected positions are zero")

# ---------------------------------------------------------------- real tiny model: ratio = 1 on the same view, gradients flow
torch.manual_seed(0)
actor = DiffusionTransformerLM(CFG)
reference = copy.deepcopy(actor)
reference.requires_grad_(False)
actor.eval()
reference.eval()
ids = torch.randint(10, 200, (B, L))
ids[:, 0] = BOS
cv = canvas
vw = O.make_scoring_view(ids, cv, zero, am, MASK)
lm = cv.clone()
lm[0, -5:] = False
lm[1, -2:] = False  # variable response lengths
with torch.no_grad():
    old = O.selected_token_logps(actor, vw, am, ids, lm).detach().clone()
    ref = O.selected_token_logps(reference, vw, am, ids, lm).detach().clone()
new = O.selected_token_logps(actor, vw, am, ids, lm)
check(new.requires_grad and not old.requires_grad and not ref.requires_grad, "current scores carry gradients; old/reference caches are detached")
check(float((new.detach() - old).abs().max()) < 1e-6, "identical actor/old weights on the same view give ratios ~ 1")
check(float((ref - old).abs().max()) < 1e-6, "actor and reference agree at initialisation")
check(torch.equal(O.selected_token_logps(actor, vw, am, ids, lm), new), "scoring is deterministic")
advs = torch.tensor([0.5, -0.25, -0.25])
loss = O.diffu_grpo_loss(new, old, ref, lm, advs)
loss.backward()
gn = sum(float(p.grad.abs().sum()) for p in actor.parameters() if p.grad is not None)
check(gn > 0 and all(p.grad is None for p in reference.parameters()), "gradients reach the actor through masked_scatter; the reference has none")

# ---------------------------------------------------------------- toy categorical: gradient direction
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.z = nn.Parameter(torch.zeros(L, V))

    def forward(self, ids, attention_mask=None):
        return self.z[None].expand(ids.shape[0], -1, -1)


def prob_of(model, target, mask):
    with torch.no_grad():
        return O.selected_token_logps(model, view[:1], am[:1], target[:1], mask[:1]).exp()[mask[:1]]


tgt1 = torch.randint(10, 100, (1, L))
m1 = canvas[:1].clone()
for sign in (+1.0, -1.0):
    toy = Toy()
    ref_toy = copy.deepcopy(toy)
    before = prob_of(toy, tgt1, m1)
    old_l = O.selected_token_logps(toy, view[:1], am[:1], tgt1, m1).detach()
    ref_l = old_l.clone()
    cur = O.selected_token_logps(toy, view[:1], am[:1], tgt1, m1)
    O.diffu_grpo_loss(cur, old_l, ref_l, m1, torch.tensor([sign]), beta=0.0).backward()
    with torch.no_grad():
        toy.z -= 0.5 * toy.z.grad  # a small gradient-descent step on the loss
    after = prob_of(toy, tgt1, m1)
    check(bool((after > before).all()) if sign > 0 else bool((after < before).all()),
          f"{'positive' if sign > 0 else 'negative'} advantage {'raises' if sign > 0 else 'lowers'} the selected token's probability")

# ---------------------------------------------------------------- zero advantage and beta
toy = Toy()
toy.z.data.normal_(0, 0.5)
old_l = O.selected_token_logps(toy, view[:1], am[:1], tgt1, m1).detach()
cur = O.selected_token_logps(toy, view[:1], am[:1], tgt1, m1)
O.diffu_grpo_loss(cur, old_l, old_l, m1, torch.tensor([0.0]), beta=0.0).backward()
check(float(toy.z.grad.abs().max()) == 0.0, "all advantages zero and beta=0 -> exactly zero policy gradient")
toy.z.grad = None
shifted_ref = old_l - 0.7
cur = O.selected_token_logps(toy, view[:1], am[:1], tgt1, m1)
O.diffu_grpo_loss(cur, old_l, shifted_ref, m1, torch.tensor([0.0]), beta=0.04).backward()
check(float(toy.z.grad.abs().max()) > 0, "zero advantage but beta>0 and actor != reference -> the KL term still produces a gradient")

# ---------------------------------------------------------------- clipping
def single_token_grad(ratio, advantage, eps=0.2):
    """d loss / d new_logp for one token whose old log-prob is 0 and whose ratio is `ratio`."""
    new_lp = torch.full((1, 1), float(torch.tensor(ratio).log()), requires_grad=True)
    old_lp = torch.zeros(1, 1)
    mask = torch.ones(1, 1, dtype=torch.bool)
    O.diffu_grpo_terms(new_lp, old_lp, old_lp + new_lp.detach(), mask, torch.tensor([advantage]), clip_epsilon=eps, beta=0.0)["loss"].sum().backward()
    return float(new_lp.grad)


check(single_token_grad(1.5, +1.0) == 0.0, "A>0 and ratio above 1+eps: clipped, zero gradient")
check(single_token_grad(0.5, -1.0) == 0.0, "A<0 and ratio below 1-eps: clipped, zero gradient")
check(single_token_grad(1.5, -1.0) != 0.0, "A<0 and ratio above 1+eps: unclipped (min takes rho*A), gradient flows")
check(single_token_grad(0.5, +1.0) != 0.0, "A>0 and ratio below 1-eps: unclipped, gradient flows")
check(single_token_grad(1.0, +1.0) != 0.0, "ratio 1: unclipped")
t = O.diffu_grpo_terms(torch.tensor([[0.0, 0.5]]), torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2, dtype=torch.bool), torch.tensor([1.0]), beta=0.0)
check(t["clipped"].tolist() == [False, True], "clip indicator marks only the clipped token")

# ---------------------------------------------------------------- KL proxy
n = torch.tensor([[0.1, -0.3, 0.7]])
mask3 = torch.ones(1, 3, dtype=torch.bool)
t0 = O.diffu_grpo_terms(n, n, n, mask3, torch.tensor([0.0]), beta=1.0)
check(float(t0["kl_proxy"].abs().max()) < 1e-7, "KL proxy is zero for identical selected-token probabilities")
ref2 = n + torch.tensor([[0.5, -0.4, 0.9]])
t1 = O.diffu_grpo_terms(n, n, ref2, mask3, torch.tensor([0.0]), beta=1.0)
d = ref2 - n
check(bool((t1["kl_proxy"] >= 0).all()) and near(t1["kl_proxy"].sum(), (d.exp() - d - 1).sum()), "KL proxy = exp(d) - d - 1 >= 0")
check(near(O.diffu_grpo_terms(n, n, ref2, mask3, torch.tensor([0.0]), beta=0.04)["loss"].sum(), 0.04 * (d.exp() - d - 1).sum()), "loss = -policy + beta * KL proxy")
try:
    O.diffu_grpo_terms(torch.tensor([[-1e4]]), torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), torch.tensor([1.0]))
    check(False, "non-finite loss must raise")
except FloatingPointError:
    check(True)

# ---------------------------------------------------------------- token reduction: microbatches == full batch (variable lengths)
actor.zero_grad()
terms_full = O.diffu_grpo_terms(O.selected_token_logps(actor, vw, am, ids, lm), old, ref, lm, advs)
total = int(lm.sum())
check(total == int(lm[0].sum()) + int(lm[1].sum()) + int(lm[2].sum()) and int(lm[0].sum()) != int(lm[2].sum()), "variable response lengths in the batch")
full_loss = terms_full["loss"].mean()
full_loss.backward()
g_full = [p.grad.clone() for p in actor.parameters() if p.grad is not None]
actor.zero_grad()
acc = 0.0
for rows in ([0], [1, 2]):  # two unequal microbatches
    idx = torch.tensor(rows)
    sub = O.diffu_grpo_terms(O.selected_token_logps(actor, vw[idx], am[idx], ids[idx], lm[idx]), old[idx], ref[idx], lm[idx], advs[idx])
    wl = O.token_weighted_loss(sub, total)
    wl.backward()
    acc += float(wl.detach())
g_mb = [p.grad.clone() for p in actor.parameters() if p.grad is not None]
check(near(acc, full_loss, 1e-6), "sum of token-weighted microbatch losses == full-batch token mean")
check(all(torch.allclose(a, b, atol=1e-6, rtol=1e-4) for a, b in zip(g_full, g_mb)), "accumulated microbatch gradient == full-batch gradient")
# the naive average of local means is NOT the same (that is why the weighting is explicit)
loc = [O.diffu_grpo_terms(O.selected_token_logps(actor, vw[torch.tensor(r)], am[torch.tensor(r)], ids[torch.tensor(r)], lm[torch.tensor(r)]),
                          old[torch.tensor(r)], ref[torch.tensor(r)], lm[torch.tensor(r)], advs[torch.tensor(r)])["loss"].mean() for r in ([0], [1, 2])]
check(abs(float(sum(loc)) / 2 - float(full_loss)) > 1e-9, "the mean of local means differs from the declared global token mean")

# ---------------------------------------------------------------- reference unchanged after an actor step
snap = copy.deepcopy(reference.state_dict())
opt = torch.optim.AdamW(actor.parameters(), lr=1e-2)
opt.step()
check(all(torch.equal(v, reference.state_dict()[k]) for k, v in snap.items()), "reference parameters are unchanged after an actor update")
check(any(not torch.equal(v, actor.state_dict()[k]) for k, v in snap.items()), "the actor did change")
exit_with("test_rl_objective")
