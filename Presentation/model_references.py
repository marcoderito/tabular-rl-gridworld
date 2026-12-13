"""Analytical reference calculations only. No calls to step(), training or evaluation.
The three calculation functions reproduce report cells 31–32; configuration is
validated across the original core CSVs instead of trusting their first row.
"""
from collections import deque
from pathlib import Path
import csv
import inspect
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src'
sys.path.insert(0, str(SRC))
from environment import EnvConfig, RiskAwareMiniGridEnv
from algorithms import value_iteration, linear_epsilon_decay
from plotting import rolling_mean_by_group

def rows(name):
    with (SRC/'results'/'tables'/f'{name}.csv').open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def same(records, col):
    values = {float(r[col]) for r in records}
    if len(values) != 1 or not all(np.isfinite(v) for v in values):
        raise ValueError(f'Inconsistent or missing canonical configuration: {col}: {values}')
    return values.pop()

def safe_path_distance(env):
    start, goal = env.start_pos, env.goal_pos
    dq=deque([(start,0)]); visited={start}
    while dq:
        (r,c),dist=dq.popleft()
        if (r,c)==goal: return dist
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nxt=(r+dr,c+dc)
            if nxt not in visited and env.is_inside(nxt) and env.cell(nxt) in {'.','S','G'}:
                visited.add(nxt); dq.append((nxt,dist+1))
    raise ValueError('No ordinary-step safe path found; reconsider the deterministic target.')

def exact_model(env):
    n,na=env.n_states,env.n_actions
    R=np.zeros((n,na));P=np.zeros((n,na,n))
    for s in env.valid_states():
        for a in range(na):
            outcomes=env.transition_model(s,a)
            if not np.isclose(sum(p for p,*_ in outcomes),1):
                raise ValueError(f'Invalid transition distribution at {s},{a}')
            for prob,ns,reward,done in outcomes:
                R[s,a] += prob*reward
                if not done: P[s,a,ns] += prob
    return P,R

def expected_undiscounted_return(env, pi, epsilon=0., horizon=None):
    if horizon is None: horizon=env.config.max_steps
    P,R=exact_model(env)
    n,na=env.n_states,env.n_actions
    probs=np.zeros((n,na));probs[np.arange(n),pi]=1.0
    probs=(1.0-epsilon)*probs+epsilon/na
    reward=(probs*R).sum(1)
    trans=np.einsum('sa,sak->sk',probs,P)
    v=np.zeros(n)
    for _ in range(horizon): v=reward + trans@v
    return float(v[env.pos_to_state(env.start_pos)])

def main():
    core=rows('deterministic_summary')+rows('stochastic_summary')
    gamma,cliff,eps_start,eps_end,episodes=[same(core,k) for k in ('gamma','cliff_reward','eps_start','eps_end','n_episodes')]
    cfg=EnvConfig(stochastic=True,cliff_reward=cliff,gamma=gamma)
    det=RiskAwareMiniGridEnv(EnvConfig(stochastic=False,cliff_reward=cliff,gamma=gamma),seed=0)
    sto=RiskAwareMiniGridEnv(cfg,seed=0)
    L=safe_path_distance(det)
    target=(L-1)*cfg.normal_step_reward+cfg.goal_reward
    manhattan=sum(abs(a-b) for a,b in zip(det.start_pos,det.goal_pos))
    # The current deterministic upper-bound proof needs the Manhattan lower bound,
    # an ordinary-cost safe route, and no cheaper nonterminal moves.
    if L!=manhattan or L>cfg.max_steps or cfg.normal_step_reward>0 or max(cfg.wall_reward,cfg.traffic_reward,cfg.risky_reward)>cfg.normal_step_reward or cfg.cliff_reward>=target or target<0:
        raise ValueError('Deterministic maximum proof no longer valid for current model; review.')
    _,dpi,_=value_iteration(det,gamma=gamma)
    _,spi,_=value_iteration(sto,gamma=gamma)
    d=expected_undiscounted_return(det,dpi)
    if not np.isclose(d,target,atol=1e-6): raise ValueError('Deterministic VI and theoretical target differ')
    final_eps=linear_epsilon_decay(int(episodes)-1,int(episodes),eps_start,eps_end)
    values={
      'GridRows':sto.n_rows,'GridCols':sto.n_cols,'GridStates':sto.n_states,'GridActions':sto.n_actions,
      'ValidNonterminal':sum(not sto.is_terminal(sto.state_to_pos(s)) for s in sto.valid_states()),
      'MaxSteps':cfg.max_steps,'StartRow':sto.start_pos[0],'StartCol':sto.start_pos[1],'GoalRow':sto.goal_pos[0],'GoalCol':sto.goal_pos[1],
      'NormalReward':cfg.normal_step_reward,'WallReward':cfg.wall_reward,'TrafficReward':cfg.traffic_reward,'RiskyReward':cfg.risky_reward,'GoalReward':cfg.goal_reward,
      'CliffReward':cliff,'NormalIntended':100*cfg.normal_success_prob,'NormalSide':50*(1-cfg.normal_success_prob),
      'WindIntended':100*cfg.windy_success_prob,'WindSide':50*(1-cfg.windy_success_prob),
      'SafeDistance':L,'DetTarget':target,'DetGreedy':d,'DetEps':expected_undiscounted_return(det,dpi,final_eps),
      'StoGreedy':expected_undiscounted_return(sto,spi),'StoEps':expected_undiscounted_return(sto,spi,final_eps),
      'SmoothWindow':inspect.signature(rolling_mean_by_group).parameters['window'].default,
      'VITolerance':inspect.signature(value_iteration).parameters['theta'].default,
      'VIMaxIterations':inspect.signature(value_iteration).parameters['max_iterations'].default,
    }
    formatted={}
    for k,v in values.items():
        if not np.isfinite(v): raise ValueError(f'Non-finite reference: {k}')
        if k in ('DetGreedy','DetEps','StoGreedy','StoEps','DetTarget'): s=f'{v:+.3f}'
        elif k=='VITolerance':
            m,e=f'{v:.0e}'.split('e');s=rf'\ensuremath{{{m}\times10^{{{int(e)}}}}}'
        else: s=f'{v:g}'
        formatted[k]=s
    out=HERE/'.build'/'model_references.tex';out.parent.mkdir(exist_ok=True)
    out.write_text('% Generated by model_references.py; do not edit. Analytical/model values, not CSV copies.\n'+''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in formatted.items()),encoding='utf-8')
    print('Analytical references:', {k:formatted[k] for k in ('DetTarget','DetEps','StoGreedy','StoEps')})
if __name__=='__main__': main()
