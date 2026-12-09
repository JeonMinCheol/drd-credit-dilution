"""Identification and credit-error diagnostics for additive splits . Environment-agnostic: reads
batches written by rev1127_collect_pi.py (SMAX) or runs/mpe/rev1127_mpe_pi.py (MPE).

Fit on the batch of one actor (--train), evaluate on the batch of another actor (--test, same method and team size):
  LRD  d(o_i, a_i), sum_i d_i fitted to the team reward on non-terminal steps (the LRD reward model; own inputs)
  boot B refits of d on bootstrap resamples of the training states, each from its own initialisation
  G    state-only regression g(x): attention over all agents' observations, no actions
  LIDR R(o_i, a) fitted per agent to the team reward; credit R(o_i, a_i) - max_a R(o_i, a) (local obs replaces s + o_i)
  DR   joint model R(o, a) (attention over (o_j, a_j) tokens); credit r - sum_c pi_i(c) R(c, a^-i). In the counterfactual
       part "dr" is the joint model's own-action effect; Dr.Reinforce's credit does not use it (its own-action part is the
       realised r, so it is aligned with c by construction and the model only enters the action-independent baseline)
With pi the stored policy probabilities, d_bar_i = sum_a pi(a|o_i) d(o_i, a) (state part) and d_til_i = d_i - d_bar_i
(own-action part, mean zero under the policy). Trained term u_i = N d_i - sum_j d_j = u_til_i + u_bar_i.
S37 outputs: held-out R^2 of sum d; R^2 of the state part sum d_bar; partial R^2 of the action part after the state part
(internal: 1 - SSE(sum d)/SSE(sum d_bar); external: 1 - SSE(g + sum d_til)/SSE(g)); variance shares of u_til and u_bar
in u; split stability over the B refits (mean pairwise correlation and dispersion ratio of u, u_til, u_bar, sum d, sum d_bar).
S36 outputs (SMAX, oracle present): pooled and within-step correlation of each method's per-agent term with the refined
oracle split; and on the counterfactual states the policy-weighted correlation of each method's own-action part with
c_i(x, a) = E[r - bonus | x, a] - E_pi[...] (plain and corrected for the Monte Carlo noise of c).
usage: JAX_PLATFORMS=cpu python rev1127_ident_fit.py --train results/rev_pi/rev_pi_q_ckteam20_s0_c3.npz \
          --test results/rev_pi/rev_pi_q_ckteam20_s1_c3.npz --out results/rev_ident_team20.json
"""
import argparse
import json
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

p = argparse.ArgumentParser()
p.add_argument("--train", required=True)
p.add_argument("--test", required=True)
p.add_argument("--out", required=True)
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--batch", type=int, default=256, help="states per Adam step")
p.add_argument("--B", type=int, default=4, help="bootstrap refits")
p.add_argument("--max-train", type=int, default=20000, help="non-terminal training states used (random subset)")
p.add_argument("--max-test", type=int, default=8000)
p.add_argument("--dr-states", type=int, default=1500, help="test states for the DR-style credit (N x A joint evaluations each)")
p.add_argument("--skip", nargs="*", default=[], help="any of: lidr dr g")
args = p.parse_args()
t0 = time.time()


def load(path, nmax, rng):
    z = np.load(path)
    nt = ~z["done"]
    t, e = np.nonzero(nt)
    if len(t) > nmax:
        idx = np.sort(rng.choice(len(t), nmax, replace=False))
        t, e = t[idx], e[idx]
    d = dict(obs=z["obs"][t, e].astype(np.float32), act=z["action"][t, e], probs=z["probs"][t, e].astype(np.float32),
             r=z["reward"][t, e].astype(np.float32), alive=z["alive"][t, e])
    d["probs"] /= d["probs"].sum(-1, keepdims=True)
    d["avail"] = z["avail"][t, e] if "avail" in z.files else np.ones_like(d["probs"], np.uint8)
    if "oracle_ref" in z.files:
        d["od"] = z["oracle_ref"][t, e]
    cf = {k: z[k] for k in z.files if k.startswith("cf_")}
    return d, cf, int(z["A"]) if "A" in z.files else d["probs"].shape[-1]


rng = np.random.default_rng(0)
tr, _, A = load(args.train, args.max_train, rng)
te, cf, _ = load(args.test, args.max_test, rng)
S_tr, N, D = tr["obs"].shape
print(f"train {S_tr} states, test {len(te['r'])} states, N={N}, obs {D}, A={A}  [{time.time() - t0:.0f}s]", flush=True)
sst = float(tr["r"].var())


class AddNet(nn.Module):  # d(o, a): same layers as the LRD RewardNet (zero-initialised output)
    @nn.compact
    def __call__(self, obs, act_oh):
        h = nn.relu(nn.Dense(128)(jnp.concatenate([obs, act_oh], -1)))
        h = nn.relu(nn.Dense(128)(h))
        return nn.Dense(1, kernel_init=nn.initializers.zeros)(h).squeeze(-1)


class SetNet(nn.Module):  # g(x) (no actions) or joint R(o, a): attention over agent tokens, mean pool
    joint: bool

    @nn.compact
    def __call__(self, obs, act_oh=None):
        x = jnp.concatenate([obs, act_oh], -1) if self.joint else obs
        tok = nn.Dense(128)(nn.relu(nn.Dense(128)(x)))
        h = nn.relu(nn.Dense(128)(tok + nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=128)(tok, tok))).mean(-2)
        out = nn.Dense(1, kernel_init=nn.initializers.zeros)(nn.relu(nn.Dense(128)(h))).squeeze(-1)
        if not self.joint:  # g(x) also gets an additive branch sum_j h(o_j), so it nests the state part of the LRD model
            out = out + nn.Dense(1, kernel_init=nn.initializers.zeros)(nn.relu(nn.Dense(128)(nn.relu(nn.Dense(128)(x))))).squeeze(-1).sum(-1)
        return out


oh = lambda a: jax.nn.one_hot(a, A)


def fit(kind, data, seed, idx_pool=None):
    """kind: lrd (sum d = r), lidr (each R_i = r), g (g(x) = r), dr (R(o, a) = r). Objective: MSE / Var(r)."""
    net = AddNet() if kind in ("lrd", "lidr") else SetNet(joint=(kind == "dr"))
    key = jax.random.PRNGKey(seed)
    o0, a0 = jnp.asarray(data["obs"][:2]), oh(jnp.asarray(data["act"][:2]))
    params = net.init(key, o0, a0) if kind != "g" else net.init(key, o0)
    tx = optax.adam(1e-3)
    obs, act, r = jnp.asarray(data["obs"]), jnp.asarray(data["act"]), jnp.asarray(data["r"])
    pool = jnp.asarray(np.arange(len(r)) if idx_pool is None else idx_pool)

    def loss(p_, i):
        o, a, y = obs[i], oh(act[i]), r[i]
        if kind == "lrd":
            return jnp.mean(jnp.square(net.apply(p_, o, a).sum(-1) - y)) / sst
        if kind == "lidr":
            return jnp.mean(jnp.square(net.apply(p_, o, a) - y[:, None])) / sst
        if kind == "g":
            return jnp.mean(jnp.square(net.apply(p_, o) - y)) / sst
        return jnp.mean(jnp.square(net.apply(p_, o, a) - y)) / sst

    @jax.jit
    def step(c, k):
        p_, s = c
        i = pool[jax.random.randint(k, (args.batch,), 0, len(pool))]
        l, g = jax.value_and_grad(loss)(p_, i)
        u, s = tx.update(g, s, p_)
        return (optax.apply_updates(p_, u), s), l
    (params, _), ls = jax.lax.scan(step, (params, tx.init(params)), jax.random.split(jax.random.fold_in(key, 1), args.iters))
    return net, params, float(ls[-200:].mean())


def batched(f, *xs, bs=1024):
    return np.concatenate([np.asarray(f(*[x[i:i + bs] for x in xs])) for i in range(0, len(xs[0]), bs)])


def d_all(net, params, obs):  # (S, N, D) -> (S, N, A)
    f = jax.jit(lambda o: jnp.moveaxis(jax.vmap(lambda a: net.apply(params, o, oh(jnp.full(o.shape[:-1], a))))(jnp.arange(A)), 0, -1))
    return batched(f, obs, bs=512)


def wcorr(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return float((w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum() + 1e-30))


def within(z, m):  # deviation from the step's mean over alive agents
    return (z - (z * m).sum(-1, keepdims=True) / np.maximum(m.sum(-1, keepdims=True), 1)) * m


def corr_within(x, y, m):
    xw, yw = within(x, m), within(y, m)
    return float((xw * yw).sum() / np.sqrt((xw ** 2).sum() * (yw ** 2).sum() + 1e-30))


def corr_pooled(x, y, m):
    return wcorr(x.ravel(), y.ravel(), m.ravel().astype(float))


res = {"args": vars(args), "N": N, "A": A, "n_train": int(S_tr), "n_test": int(len(te["r"]))}
m_te = te["alive"].astype(float)
r_te = te["r"]
SST = float(((r_te - r_te.mean()) ** 2).sum())
sse = lambda pred: float(((r_te - pred) ** 2).sum())

# ---------------------------------------------------------------- LRD fit and its parts
net, P, l_tr = fit("lrd", tr, 0)
DA = d_all(net, P, te["obs"])                                                    # (S, N, A)
d = np.take_along_axis(DA, te["act"][..., None], -1)[..., 0]
dbar = (te["probs"] * DA).sum(-1)
dtil = d - dbar
u, ubar = N * d - d.sum(-1, keepdims=True), N * dbar - dbar.sum(-1, keepdims=True)
util = u - ubar
lrd = dict(train_loss=l_tr, r2=1 - sse(d.sum(-1)) / SST, r2_state_internal=1 - sse(dbar.sum(-1)) / SST,
           partial_r2_internal=1 - sse(d.sum(-1)) / sse(dbar.sum(-1)),
           var_share_sum_dtil=float(dtil.sum(-1).var() / d.sum(-1).var()),
           var_share_util=float((util ** 2 * m_te).sum() / (((u - (u * m_te).sum() / m_te.sum()) ** 2) * m_te).sum()),
           var_share_ubar=float(((ubar - (ubar * m_te).sum() / m_te.sum()) ** 2 * m_te).sum() /
                                (((u - (u * m_te).sum() / m_te.sum()) ** 2) * m_te).sum()),
           corr_util_ubar=corr_pooled(util, ubar, m_te),

           var_share_util_rep=float((dtil ** 2 * m_te).sum() / (((d - (d * m_te).sum() / m_te.sum()) ** 2) * m_te).sum()))
if "g" not in args.skip:
    gnet, gP, _ = fit("g", tr, 0)
    g = batched(jax.jit(lambda o: gnet.apply(gP, o)), te["obs"])
    lrd.update(r2_g=1 - sse(g) / SST, partial_r2_external=1 - sse(g + dtil.sum(-1)) / sse(g))
if "od" in te:
    od = te["od"]
    lrd.update(corr_oracle_pooled=corr_pooled(d, od, m_te), corr_oracle_within=corr_within(d, od, m_te),
               corr_oracle_within_dtil=corr_within(dtil, od, m_te), corr_oracle_within_dbar=corr_within(dbar, od, m_te))
res["lrd"] = lrd
print("LRD: " + "  ".join(f"{k} {v:.3f}" for k, v in lrd.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)

# ---------------------------------------------------------------- bootstrap refits: split stability
U = {"u": [u], "util": [util], "ubar": [ubar], "sum_d": [d.sum(-1)], "sum_dbar": [dbar.sum(-1)], "d": [d]}
for b in range(1, args.B + 1):
    idx = np.random.default_rng(100 + b).integers(0, S_tr, S_tr)
    nb, Pb, _ = fit("lrd", tr, b, idx)
    DAb = d_all(nb, Pb, te["obs"])
    db = np.take_along_axis(DAb, te["act"][..., None], -1)[..., 0]
    dbb = (te["probs"] * DAb).sum(-1)
    ub, ubb = N * db - db.sum(-1, keepdims=True), N * dbb - dbb.sum(-1, keepdims=True)
    for k, v in (("u", ub), ("util", ub - ubb), ("ubar", ubb), ("sum_d", db.sum(-1)), ("sum_dbar", dbb.sum(-1)), ("d", db)):
        U[k].append(v)
    print(f"  refit {b}: R2 {1 - sse(db.sum(-1)) / SST:.3f}  [{time.time() - t0:.0f}s]", flush=True)
stab = {}
for k, vs in U.items():
    V = np.stack(vs)                                                             # (B+1, S[, N])
    w = np.ones(V.shape[1:]) if V.ndim == 2 else m_te
    cs = [wcorr(V[i].ravel(), V[j].ravel(), w.ravel()) for i in range(len(V)) for j in range(i + 1, len(V))]
    mean_b = V.mean(0)
    disp = float((V.var(0, ddof=1) * w).sum() / (((mean_b - (mean_b * w).sum() / w.sum()) ** 2) * w).sum())
    stab[k] = dict(mean_pair_corr=float(np.mean(cs)), min_pair_corr=float(np.min(cs)), dispersion_ratio=disp)
    if V.ndim == 3:  # within-step version (the credit part)
        csw = [corr_within(V[i], V[j], m_te) for i in range(len(V)) for j in range(i + 1, len(V))]
        stab[k]["mean_pair_corr_within"] = float(np.mean(csw))
res["stability"] = stab
print("stability: " + "  ".join(f"{k} r={v['mean_pair_corr']:.3f} disp={v['dispersion_ratio']:.3f}" for k, v in stab.items()), flush=True)

# ---------------------------------------------------------------- other methods (offline analogues)
other = {}
if "lidr" not in args.skip:
    ln_, lP, _ = fit("lidr", tr, 0)
    RA = d_all(ln_, lP, te["obs"])
    RA_m = np.where(te["avail"] > 0, RA, -np.inf)
    Dl = np.take_along_axis(RA, te["act"][..., None], -1)[..., 0] - RA_m.max(-1)
    other["lidr"] = dict(net=ln_, P=lP)
    if "od" in te:
        res["lidr"] = dict(corr_oracle_pooled=corr_pooled(Dl, te["od"], m_te), corr_oracle_within=corr_within(Dl, te["od"], m_te))
        print("LIDR-style: " + "  ".join(f"{k} {v:.3f}" for k, v in res["lidr"].items()), flush=True)
if "dr" not in args.skip:
    jn, jP, _ = fit("dr", tr, 0)
    other["dr"] = dict(net=jn, P=jP)
    ns = min(args.dr_states, len(r_te))
    o_s, a_s, p_s = te["obs"][:ns], te["act"][:ns], te["probs"][:ns]

    II, CC = np.meshgrid(np.arange(N), np.arange(A), indexing="ij")
    II, CC = jnp.asarray(II.ravel()), jnp.asarray(CC.ravel())

    @jax.jit
    def cf_joint(o, a):  # (B, N, D), (B, N) -> R with agent i's action set to c: (B, N, A)
        R_ = jax.vmap(lambda i, c: jn.apply(jP, o, oh(a.at[:, i].set(c))))(II, CC)          # (N*A, B)
        return R_.reshape(N, A, -1).transpose(2, 0, 1)
    RC = batched(cf_joint, o_s, a_s, bs=64)
    Ddr = te["r"][:ns, None] - (p_s * RC).sum(-1)
    if "od" in te:
        res["dr"] = dict(corr_oracle_pooled=corr_pooled(Ddr, te["od"][:ns], m_te[:ns]),
                         corr_oracle_within=corr_within(Ddr, te["od"][:ns], m_te[:ns]), n_states=int(ns))
        print("DR-style: " + "  ".join(f"{k} {v:.3f}" for k, v in res["dr"].items()), flush=True)

# ---------------------------------------------------------------- counterfactual states: own-action part vs c_i
if cf:
    alive_c = cf["cf_alive"].astype(bool)                                        # (Sc, N)
    pc = cf["cf_probs"].astype(np.float64)
    pc /= pc.sum(-1, keepdims=True)
    avc = cf["cf_avail"] > 0
    oc = cf["cf_obs"].astype(np.float32)
    rr = cf["cf_r"] - cf["cf_won"]                                               # (Sc, N, A, J): reward without the bonus
    J = rr.shape[-1]
    mr = rr.mean(-1)
    c = mr - (pc * mr).sum(-1, keepdims=True)                                    # own-action effect, pi-centred
    noise = rr.var(-1, ddof=1) / J                                               # Monte Carlo variance of each mean
    W = pc * avc * alive_c[..., None]
    cen = lambda x: x - (pc * x).sum(-1, keepdims=True)
    var_c = (W * c ** 2).sum() / W.sum()
    # reliability of c-hat from a split-half estimate (disjoint teammate draws), stepped up to J draws (Spearman-Brown);
    # the earlier plug-in noise formula ignored that the draws are shared across own actions and over-stated the noise
    h = J // 2
    c_h1 = rr[..., :h].mean(-1); c_h1 = c_h1 - (pc * c_h1).sum(-1, keepdims=True)
    c_h2 = rr[..., h:].mean(-1); c_h2 = c_h2 - (pc * c_h2).sum(-1, keepdims=True)
    rho_c = float((W * c_h1 * c_h2).sum() / np.sqrt((W * c_h1 ** 2).sum() * (W * c_h2 ** 2).sum()))
    rel = max(2 * rho_c / (1 + rho_c), 1e-6)

    def cmp(x):
        xc = cen(x)
        cr = float((W * xc * c).sum() / np.sqrt((W * xc ** 2).sum() * (W * c ** 2).sum()))
        slope = float((W * xc * c).sum() / (W * c ** 2).sum())
        return dict(corr=cr, corr_noise_corrected=float(cr / np.sqrt(rel)), slope=slope,
                    sd_ratio=float(np.sqrt((W * xc ** 2).sum() / (W * c ** 2).sum())))
    cres = {"n_states": int(len(c)), "J": int(J), "reliability_c": float(rel), "split_half_rho_c": rho_c, "sd_c": float(np.sqrt(var_c)),
            "share_c_zero": float((W * (np.abs(c) < 1e-9)).sum() / W.sum())}
    cres["lrd"] = cmp(d_all(net, P, oc))
    if "lidr" in other:
        cres["lidr"] = cmp(d_all(other["lidr"]["net"], other["lidr"]["P"], oc))
    if "dr" in other:
        jn, jP = other["dr"]["net"], other["dr"]["P"]
        kk = np.random.default_rng(7)
        Jp = 8
        acts = np.stack([np.stack([kk.choice(A, size=Jp, p=pc[s, j]) for j in range(N)], -1) for s in range(len(pc))])  # (Sc, Jp, N)

        II2, CC2 = np.meshgrid(np.arange(N), np.arange(A), indexing="ij")
        II2, CC2 = jnp.asarray(II2.ravel()), jnp.asarray(CC2.ravel())

        @jax.jit
        def er(o, a):  # E over teammate draws of R(o, a with agent i's action set to c): (B, N, A); a (B, Jp, N)
            def one(i, cc):
                return jax.vmap(lambda aj: jn.apply(jP, o, oh(aj.at[:, i].set(cc))), in_axes=1)(a).mean(0)
            return jax.vmap(one)(II2, CC2).reshape(N, A, -1).transpose(2, 0, 1)
        cres["dr"] = cmp(batched(er, oc, acts, bs=16))
    if "cf_ref" in cf:  # the refined oracle share's own-action part (terminal samples excluded)
        okt = ~cf["cf_term"]
        mref = np.where(okt, cf["cf_ref"], 0).sum(-1) / np.maximum(okt.sum(-1), 1)
        cres["oracle_split"] = cmp(mref)
    res["cf"] = cres
    print("own-action part vs c_i: " + json.dumps({k: v for k, v in cres.items()}, default=float), flush=True)
json.dump(res, open(args.out, "w"), indent=1, default=float)
print(f"saved {args.out}  [{time.time() - t0:.0f}s]", flush=True)
