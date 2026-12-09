"""
Asynchronous Advantage Actor-Critic (thread-based workers, shared global network + shared Adam).
Works for ClassicalAC and QuantumAC.  Windows-friendly (no multiprocessing).
Caveat: Python threads share the GIL, so the speed-up from more workers is modest for simulated circuits.
"""
import threading
import time

import numpy as np
import torch
from torch.distributions import Categorical, Normal

from .agents import make_agent
from .portfolio_env import PortfolioEnv


def _dist(mu, std):
    """std is None -> discrete policy (mu = logits)"""
    return Categorical(logits=mu) if std is None else Normal(mu, std)


def evaluate_policy(model, env, deterministic=True, return_infos=False):
    model.eval()
    obs, done = env.reset(start=0), False
    rets, turns, ws, infos = [], [], [], []
    with torch.no_grad():
        while not done:
            mu, std, _ = model(torch.from_numpy(obs).unsqueeze(0))
            if deterministic:
                a = mu[0].argmax() if std is None else mu[0]
            else:
                a = _dist(mu[0], std).sample()
            obs, _, done, info = env.step(a.item() if std is None else a.numpy())
            rets.append(info["net_return"]); turns.append(info["turnover"]); ws.append(info["weights"]); infos.append(info)
    model.train()
    if return_infos:
        return np.array(rets), np.array(turns), np.array(ws), infos
    return np.array(rets), np.array(turns), np.array(ws)


def train_a3c(agent_kw, train_env_kw, val_env, val_metric_fn, workers=4, episodes=300, n_steps=20, lr=3e-4,
              gamma=0.99, beta=0.01, eval_every=25, seed=0, log=print, env_cls=PortfolioEnv, select="best"):
    """select: 'best' = keep the snapshot with the best validation score; 'last' = keep the final weights"""
    torch.manual_seed(seed)
    probe = env_cls(**train_env_kw)
    obs_dim, act_dim = probe.obs_dim, probe.act_dim
    glob = make_agent(obs_dim=obs_dim, act_dim=act_dim, **agent_kw)
    opt = torch.optim.Adam(glob.parameters(), lr=lr)
    lock = threading.Lock()
    state = dict(ep=0, returns=[], best=-1e9, best_state=None, best_ep=0, evals=[])

    def worker(wid):
        local = make_agent(obs_dim=obs_dim, act_dim=act_dim, **agent_kw)
        env = env_cls(**{**train_env_kw, "seed": seed * 100 + wid})
        while True:
            with lock:
                if state["ep"] >= episodes:
                    return
                state["ep"] += 1
                local.load_state_dict(glob.state_dict())
            obs, done, ep_ret = env.reset(), False, 0.0
            while not done:
                S, A, Rw = [], [], []
                for _ in range(n_steps):
                    with torch.no_grad():
                        mu, std, _ = local(torch.from_numpy(obs).unsqueeze(0))
                        a = _dist(mu[0], std).sample()
                    act = a.item() if std is None else a.numpy()
                    nxt, r, done, _ = env.step(act)
                    S.append(obs); A.append(act); Rw.append(r); ep_ret += r
                    if done:
                        break
                    obs = nxt
                with torch.no_grad():
                    R = 0.0 if done else float(local(torch.from_numpy(obs).unsqueeze(0))[2])
                rets = []
                for r in reversed(Rw):
                    R = r + gamma * R
                    rets.append(R)
                rets = torch.tensor(rets[::-1], dtype=torch.float32)
                S_t = torch.from_numpy(np.stack(S))
                mu, std, v = local(S_t)
                dist = _dist(mu, std)
                adv = rets - v
                if std is None:                                       # discrete
                    logp, ent = dist.log_prob(torch.tensor(A)), dist.entropy()
                else:
                    A_t = torch.from_numpy(np.stack(A))
                    logp, ent = dist.log_prob(A_t).sum(-1), dist.entropy().sum(-1)
                loss = (0.5 * adv.pow(2) - logp * adv.detach() - beta * ent).mean()
                local.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                with lock:
                    for gp, lp in zip(glob.parameters(), local.parameters()):
                        gp.grad = lp.grad.detach().clone()
                    opt.step(); opt.zero_grad()
                    local.load_state_dict(glob.state_dict())
            with lock:
                state["returns"].append(ep_ret)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    t0 = time.time()
    for t in threads:
        t.start()
    eval_model = make_agent(obs_dim=obs_dim, act_dim=act_dim, **agent_kw)
    next_eval = eval_every
    while True:
        time.sleep(1.0)
        alive = any(t.is_alive() for t in threads)
        done_eps = len(state["returns"])
        if done_eps >= next_eval or not alive:
            with lock:
                snap = {k: v.clone() for k, v in glob.state_dict().items()}
            eval_model.load_state_dict(snap)
            r, tn, _ = evaluate_policy(eval_model, val_env)
            score = val_metric_fn(r)
            state["evals"].append((done_eps, float(score)))
            if score > state["best"]:
                state["best"], state["best_state"], state["best_ep"] = score, snap, done_eps
            recent = np.mean(state["returns"][:done_eps][-eval_every:]) if done_eps else float("nan")
            log(f"ep {done_eps:4d}  train_ret(avg last {eval_every})={recent:8.2f}  val_sharpe={score:6.2f}  "
                f"best={state['best']:.2f}@{state['best_ep']}  ({time.time() - t0:.0f}s)")
            next_eval = done_eps + eval_every
        if not alive:
            break
    for t in threads:
        t.join()
    if select == "last":
        state["best_ep"] = len(state["returns"])
        return glob, state
    if state["best_state"] is None:
        state["best_state"] = {k: v.clone() for k, v in glob.state_dict().items()}
    glob.load_state_dict(state["best_state"])
    return glob, state
