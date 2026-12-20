# Credit Dilution and Reward Decomposition in Parameter-Shared Multi-Agent Policy Gradients: code

Code for DRD (dilution-aware reward decomposition), accompanying the manuscript of the same title. It uses JAX with JaxMARL v0.0.7 (SMAX, MPE spread)
and Jumanji (Level-Based Foraging, LBF).

**Flag name.** The trainers select DRD with the flag `--lrd`, an earlier name of the method, together with the weight flags
below. Names that contain `lrd` or `LRD` in the code and in result files (for example `lrd_gae`, the "DRD GAE" of the paper)
refer to DRD.

Section, table and figure names below are those of the manuscript and its supplementary material; numbers are given for
convenience.

## Setup
- Python 3.10+, `jax` (GPU build), `flax`, `optax`, `distrax`, `chex`, `numpy`, `scipy`, `pyyaml`, `matplotlib`, and `wandb`,
  `hydra-core`, `omegaconf` (imported by the JaxMARL MAPPO code; logging is disabled in the configs).
- `jaxmarl==0.0.7`, and `jumanji` on `PYTHONPATH` for LBF.
- The reported runs used `jax` 0.6.2, `flax` 0.10.7, `optax` 0.2.9, `jaxmarl` 0.0.7 and `jumanji` 1.1.2.
- `patches/jaxmarl-v0.0.7_mappo_rnn_smax_obs.diff` applies our SMAX observation corrections (Supplementary Section S1,
  "Implementation details", paragraph "Observation corrections") to JaxMARL's own `baselines/MAPPO/mappo_rnn_smax.py`
  (`patch -p1` from the JaxMARL root). Our trainer already contains them (`--fix obs ws` and the default `--cond actnorm`).
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` is recommended. Runs with 512 environments may add `--mb-gather --micro 2`
  (the same updates with less memory).

Run SMAX scripts from `runs/smax` and MPE/LBF scripts from `runs/mpe`; results go to `results/` there. Each process trains the
seeds given by `--seeds` in parallel.

## Training logs and saved actors
The Zenodo record of this code also holds `drd-credit-dilution-results-v1.1.zip`: the training logs, the gradient Gram
matrices of the diagnosis and the frozen actors that the scripts below read (2,109 files), and
`drd-credit-dilution-addendum.zip`: the results added after that archive (the Gram files of the direction measurement, the
LBF runs with the relational input in the actor and critic of the team reward, GPAE, PRD-MAPPO-shared and DRD, the ablation
with the teammates' shares kept, the variance shares per actor, the sources of the randomness after the step and the no-op
floor of MPE spread; see `ADDENDUM.md` inside). Unzip both at the repository root;
they fill `runs/smax/results` (with `results/params`), `runs/mpe/results` and `runs/mpe/noop_spread.json`. With them, every table and figure is rebuilt on a
CPU, from `REP=1 python paper/scripts/agent_var_ci.py` in "Diagnosis on frozen actors" on; the training and diagnosis
commands are needed only to produce these files again.

## DRD (Section 5 "Method", Algorithm 1)
- `--lrd`: the reward model $d_\phi(o_i,a_i)$, shared by all agents and refitted to the team reward at every update.
- `--rm-replace`: the per-agent reward of Eq. (2), $r^i_t=(1-\beta)\,r_t+\beta N d^i_t$.
- `--rm-beta 1 --rm-tfrac 0.25`: the weight of Eq. (5), $\beta=\min\{1,(1-p)/(1-p_0)\}$ with $p_0=0.25$ (1 for the first quarter of training,
  then linear to 0). `--rm-tfrac U0` starts the decay at the fraction U0 of training; without `--rm-tfrac`, $\beta=1$ throughout.
- SMAX also uses `--rm-norm --rm-steps 128` (128 Adam steps per update); MPE and LBF use the default 32. LBF adds
  `--rm-feat bin`, the relational input of Section 6.1 "Experimental setup" (distance bins and levels).

The final DRD runs, for example at 20 SMAX units and 24 MPE or LBF agents:
```
python dyn_smax.py --map smacv2_20_units --seeds 0 --steps 1e7 --fix obs ws --diag \
    --lrd --rm-norm --rm-steps 128 --rm-beta 1 --rm-tfrac 0.25 --rm-replace --out results/fin_20u_s0.json
python run_mpe.py --n 24 --seeds 0 1 2 3 --lrd --rm-beta 1 --rm-tfrac 0.25 --rm-replace --out results/fin_mpe24_s0.json
python run_mpe.py --env lbf --n 24 --seeds 0 --steps 1e7 --envs 128 --lbf-reward-scale 100 \
    --lrd --rm-feat bin --rm-beta 1 --rm-tfrac 0.25 --rm-replace --cf-diag --out results/fin_lbf24_s0.json
```
`--cf-diag` only logs the simulator's counterfactual credit next to the learned one. The SMAX runs also passed
`--ckpt-every 152`, which only saves actor checkpoints.

## Main results (Section 6.2 "Experimental results")
Table 2 (final scores on every benchmark), Fig. 2 (comparison with credit-assignment methods as the team grows), Fig. 3 (training
curves at the largest team), Fig. 4 (training as the team grows) and Supplementary Tables S11 and S12 and Fig. S2. Seeds 0 to 7; SMAX with
N = 5, 10, 20, 30 units, MPE spread with N = 3, 6, 12, 24, 32 agents, LBF with N = 8, 16, 24, 32 agents. Each command is the
base command of its benchmark followed by the method's flags:

- SMAX: `python dyn_smax.py --map smacv2_{N}_units --seeds S --steps 1e7 --fix obs ws --diag ... --out results/<name>.json`
- MPE spread: `python run_mpe.py --n N --seeds S ... --out results/<name>.json`
- LBF: `python run_mpe.py --env lbf --n N --seeds S --steps 1e7 --envs 128 --lbf-reward-scale 100 ... --out results/<name>.json`

| Method | SMAX | MPE spread | LBF |
|---|---|---|---|
| Team reward | (none) | (none) | (none) |
| DRD | `--lrd --rm-norm --rm-steps 128 --rm-beta 1 --rm-tfrac 0.25 --rm-replace` | `--lrd --rm-beta 1 --rm-tfrac 0.25 --rm-replace` | `--lrd --rm-feat bin --rm-beta 1 --rm-tfrac 0.25 --rm-replace --cf-diag` |
| STAS (our per-step adaptation) | `--shapley --rm-norm --rm-steps 128 --rm-stas-layers 1` | `--lrd --rm-base stas --rm-stas-layers 1 --rm-norm` | `--lrd --rm-base stas --rm-stas-layers 1 --rm-feat bin --cf-diag` |
| GPAE | `--credit gpae` | `--gpae` | `--gpae` |
| LIDR | `--lidr --rm-norm --rm-steps 128` | `--lrd --rm-base lidr --rm-norm` | `--lrd --rm-base lidr --rm-feat bin --cf-diag` |
| Dr.ReinforceR | `--dr --rm-norm --rm-steps 128` | `--lrd --rm-base dr --rm-norm` | `--lrd --rm-base dr --rm-feat bin --cf-diag` |
| PRD-MAPPO-shared | `--prd --prd-scale` | `--prd --prd-scale` | `--prd --prd-scale` |
| Individual reward (reference) | `--oracle --oracle-refined` | | `--oracle` |

In `run_mpe.py`, `--rm-base` gives each agent the baseline's reward instead of DRD's; it needs `--lrd` only to switch on the
reward-model code. LBF reward models always use the normalized objective. The baselines are described in Supplementary
Section S3 "Baseline implementations".

**Learning rates** (Supplementary Table S2). Every method uses the learning rate selected for it on each benchmark, passed with
`--lr` (default 2e-3, annealed linearly). The rates were chosen at the largest team on seeds 8 to 11, from 5e-4, 1e-3 and 2e-3,
with 2.5e-4 or 4e-3 added when the best rate was at the edge of the grid:

| Method | SMAX | MPE spread | LBF |
|---|---|---|---|
| Team reward | 2e-3 | 2.5e-4 | 2e-3 |
| DRD | 2e-3 | 2e-3 | 2.5e-4 |
| STAS | 1e-3 | 2.5e-4 | 2e-3 |
| GPAE | 5e-4 | 2.5e-4 | 2.5e-4 |
| LIDR | 1e-3 | 1e-3 | 2e-3 |
| Dr.ReinforceR | 5e-4 | 2.5e-4 | 2e-3 |
| PRD-MAPPO-shared | 1e-3 | 2e-3 | 2e-3 |

In LBF, DRD uses 2.5e-4 in every run, including the ablations, the input controls and the decay-start runs. The result files
of runs at a tuned rate start with `tl_`; `paper_kbs/scripts/tuned.py` maps each run to them.

## Further training runs
- Maps with fixed unit types (Supplementary Table S13): the SMAX team-reward and DRD commands with `--map 3m`, `8m`, `10m_vs_11m`, `25m` or
  `27m_vs_30m`. "Without decay" is the DRD command without `--rm-tfrac 0.25`.
- Ablations (Section 6.4 "Ablations", Table 3; SMAX 20 units, LBF and MPE spread with 24 agents): the DRD command plus
  `--rm-actcenter` (own-action part only), `--rm-stateonly` (state part only), `--rm-pbstate` (own-action part + state
  shaping) or `--rm-keepteam` (teammates' shares kept). IPPO critic: the team-reward or DRD command plus `--critic-input local` (SMAX) or `--critic-local` (MPE, LBF).
- Decay start (Supplementary Fig. S3): seeds 8 to 11 on `smacv2_20_units`, `27m_vs_30m`, and LBF and MPE spread with 24 agents; the DRD
  command with `--rm-tfrac U0` for U0 = 0, 0.25, 0.5, 0.75, or without `--rm-tfrac` (start 1, no decay), and the team reward
  on the same seeds.
- LBF input controls (Supplementary Table S14): DRD with absolute coordinates is the LBF DRD command without `--rm-feat bin`;
  the team reward with the relational input in the critic adds `--critic-feat bin` to the team-reward command. "All relational":
  the LBF command of the team reward, GPAE, PRD-MAPPO-shared or DRD plus `--actor-feat bin --critic-feat bin`, seeds 0 to 7, at the
  learning rates of Supplementary Table S2; `cd runs/mpe && python rel_summary.py` prints the comparison.
- Other settings for the team reward (Supplementary Section S1): `--value-norm --ent 0.01`, or `--official-hp` (networks and
  PPO settings of the official GPAE code).

## Diagnosis on frozen actors
Section 4 "Diagnosis of the Team-Reward Signal" (Table 1), Section 6.3 "Analysis" and Supplementary Section S2
"Diagnosis details" (Supplementary Tables S4 to S8).

**Table 1a** (SMAX 20 units, team reward, seeds 0 to 7): 512 environments with `--envs 512 --steps 4e7` (the same number of
updates as 128 environments); the restricted rows add `--actor-frac 0.25` or `--critic-frac 0.25`; the individual reward is
`--oracle --oracle-refined` and the shuffled row `--oracle-shuffle`.

**Frozen team-reward actors.** Checkpoints c1, c2, c3 (5M, 7.5M, 10M steps) are saved to
`results/params/<out stem>_s<seed>_c<i>.msgpack`:
```
python dyn_smax.py --map smacv2_{N}_units --seeds 0 1 --steps 1e7 --fix obs ws --diag --ckpt-every 152 --out results/q_ckteam{N}.json
python dyn_smax.py --map smacv2_{N}_units --seeds S --steps 1e7 --fix obs ws --diag --ckpt-every 152 --out results/q_ckteamB{N}_s{S}.json   # S = 2, 3; at 30 units S = 0 to 3
python dyn_smax.py --map smacv2_20_units --seeds S --steps 1e7 --fix obs ws --diag --ckpt-every 152 --ckpt-full \
    --out results/q_fullteam20_s{S}.json   # S = 0, 1; also saves the critic and optimizer state
```

**Table 1b** (variance shares), for S = 0, 1 and C = 1, 3; `paper_kbs/scripts/kbs_tab_diag.py` prints them with the win rates of Table 1a:
```
python mirage_smax.py --map smacv2_{N}_units --params results/params/q_ckteam{N}_s{S}_c{C}.msgpack --envs 64 \
    --out results/mirage_q_ckteam{N}_s{S}_c{C}_e64.json
python mirage_smax.py --map smacv2_30_units --params results/params/q_ckteamB30_s{S}_s{S}_c{C}.msgpack --envs 64 --split-bonus \
    --save-states results/rev_mirage_q_ckteamB30_s{S}_s{S}_c{C}_e64.npz --out results/rev_mirage_q_ckteamB30_s{S}_s{S}_c{C}_e64.json
```
`paper_kbs/scripts/kbs_tab_diag_ci.py` gives the same shares per actor (Supplementary Table S7). **Sources of the randomness after
the step** (Supplementary Table S8), same actors; `paper_kbs/scripts/kbs_tab_crn.py` writes the table:
```
python mirage_crn.py --map smacv2_{N}_units --params results/params/q_ckteam{N}_s{S}_c{C}.msgpack --out results/crn_ckteam{N}_s{S}_c{C}.json
python mirage_crn.py --map smacv2_30_units --params results/params/q_ckteamB30_s{S}_s{S}_c{C}.msgpack \
    --out results/crn_ckteamB30_s{S}_s{S}_c{C}.json
```
The no-op floor of MPE spread (Supplementary Table S10): `cd runs/mpe && JAX_PLATFORMS=cpu python noop_spread.py`.

`gref_smax.py` computes the group gradients of team GAE and DRD GAE and the simulator reference gradient; `--rep` gives DRD
GAE the reward of Eq. (2) at $\beta=1$. Common flags, written `<common>` below:
`--m 16 --groups 16 --chunks 32 --stride 4 --K 8 --tail 100 --disc both --fast-gae --block-envs 16384 --seed 0 --boot 0 --agent-var --rep`.

**SNR** (Supplementary Table S4, Fig. 1b), for the 4 actors x 3 checkpoints at each of 5, 10, 20 and 30 units, with
`<actor>` = `q_ckteam{N}_s{0,1}` (tag `team{N}_s{0,1}`) or `q_ckteamB{N}_s{S}_s{S}` (tag `teamB{N}_s{S}`); at 30 units all four
actors are `q_ckteamB30_s{S}_s{S}`, S = 0 to 3:
```
python gref_smax.py --map smacv2_{N}_units --params results/params/<actor>_c{C}.msgpack <common> --ref-chunks 4 \
    --gram-out results/gram_av_<tag>_c{C}_rep.npz --out results/gref_av_<tag>_c{C}_rep.json
cd ../.. && REP=1 python paper/scripts/agent_var_ci.py     # -> paper/generated/agent_var_ci_rep.json
mkdir -p paper_kbs/figdata
python -c "import json,csv; d=json.load(open('paper/generated/agent_var_ci_rep.json')); w=csv.writer(open('paper_kbs/figdata/panel_a_snr_raw.csv','w')); w.writerow(['N','actor','checkpoint','discount','signal','snr','snr_lo','snr_hi']); [w.writerow(k.split('|')+[v['snr']]+v['snr_ci']) for k,v in d.items() if k.count('|')==4]"
```

**Direction** (Supplementary Table S5), for the 5- and 10-unit actors above: the SNR command with
`--gram-out results/gram_ip_<tag>_c{C}_rep.npz --out results/gref_ip_<tag>_c{C}_rep.json`, which also stores the products of the
team-GAE and DRD-GAE group gradients (`xgram_team_gae_lrd_gae`); then `cd runs/smax && python ip_summary.py` writes
`results/gref_ip_summary.json`.

**Full PPO update** (Supplementary Table S6; actors 3 and 4 are `q_fullteam20_s{0,1}`), for S = 0, 1 and C = 1, 2, 3:
```
python gref_smax.py --map smacv2_20_units --state results/params/q_fullteam20_s{S}_s{S}_c{C}_state.msgpack <common> \
    --ref-chunks 182 --dtheta 64 --dtheta-eval 512 --gram-out results/gram_fullteam20_s{S}_c{C}_dual_rep.npz \
    --out results/gref_fullteam20_s{S}_c{C}_dual_rep.json
python diag_reduce.py results/gram_fullteam20_s{S}_c{C}_dual_rep --dtheta results/gref_fullteam20_s{S}_c{C}_dual_rep_dtheta.npz
```
`diag_reduce.py` keeps the small arrays of the update replay (`--dtheta 64` gives 128 batches of 128 environments).

## Reward models and the fitted split
- Supplementary Fig. S1 (reward models) and Supplementary Table S3 (cost): $R^2$ and the correlation with each agent's damage are logged during
  training (`diag_rm_r2`, `diag_rm_corr`, averaged over the last quarter). Time per update:
  `python rev_rm_cost_stas.py --out results/rev_rm_cost_stas_64.json` (DRD and STAS timed in one process on one GPU).
  Parameter counts: `JAX_PLATFORMS=cpu python rev_rm_params.py --out results/rev_rm_params.json`.
- Own-action part of the fitted split (Supplementary Table S15): collect batches of each 10M-step team-reward actor (actors
  0 to 3 as above; actors 4 to 7 are further runs of the `q_ckteamB` command with `--out results/rev_ckteam{N}_s{S}.json`) and
  refit DRD's reward model offline on actor a, evaluated on actor a+1, for the pairs (0,1), (2,3), (4,5), (6,7):
  ```
  python rev1127_collect_pi.py --map smacv2_{N}_units --params results/params/<actor>_c3.msgpack --envs 48 --seed S \
      --out results/rev_pi/rev_pi_<actor>_c3.npz
  python rev1127_ident_fit.py --train results/rev_pi/rev_pi_<actor a>_c3.npz --test results/rev_pi/rev_pi_<actor a+1>_c3.npz \
      --out results/rev_ident_team{N}_p{a}{a+1}.json
  ```
  The own-action share column comes from a second fit with `--skip lidr dr g` (output suffix `_rep`); the first pair is named
  `rev_ident_team{N}.json`.

## Tables and figures
The scripts in `paper_kbs/scripts` read `runs/{smax,mpe}/results` and write to `paper_kbs/figures` and
`paper_kbs/floats`. Create `paper_kbs/figures` and `paper_kbs/figdata`; `paper_kbs/floats` already holds `tab_rmcost.tex` and `tab_update.tex`,
whose cells `kbs_fill_b1.py` and `kbs_tab_update_rep.py` rewrite.

| Script | Output |
|---|---|
| `kbs_tab_main.py` | Table 2 (final scores on every benchmark), Supplementary Table S2 (learning rates) |
| `kbs_fig_tables.py` | Fig. 2 (comparison with credit-assignment methods as the team grows), Supplementary Fig. S1 (reward models) |
| `kbs_fig_curves.py` | Fig. 3 (training curves at the largest team) |
| `kbs_fig_scale.py` | Fig. 4 (training as the team grows), Supplementary Fig. S2 (training needed to reach the team reward's final score) |
| `kbs_fill_b1.py` | Supplementary Table S13 (maps with fixed unit types), Table 3 (ablations), Supplementary Table S3 (reward models of DRD and STAS) |
| `kbs_tab_scores.py` | Supplementary Tables S11 (final scores) and S12 (paired differences); reads the runs as `kbs_tab_main.py` does |
| `kbs_tab_lbfctrl.py` | Supplementary Table S14 (input and critic controls in LBF) |
| `kbs_tab_ident.py` | Supplementary Table S15 (own-action part of the split) |
| `kbs_tab_ip.py` | Supplementary Table S5 (direction of the DRD GAE gradient; reads `runs/smax/results/gref_ip_summary.json`) |
| `kbs_snr_actor.py`, `kbs_snr_matched.py` | Supplementary Table S4 (SNR of every actor and the mean over actors), the SNR slopes and the matched win rate (Supplementary Section S2) |
| `kbs_fig1.py` | Fig. 1 (reads `paper_kbs/figdata/fig1_smax_per_seed.json`, written by `kbs_final_numbers.py`, and the SNR file above) |
| `kbs_tab_update_rep.py` | Supplementary Table S6 (full PPO update) |
| `kbs_tab_diag_ci.py` | Supplementary Table S7 (Table 1b per actor, bootstrap over states) |
| `kbs_tab_crn.py` | Supplementary Table S8 (sources of the randomness after the step) |
| `kbs_tab_prdmpe.py` | Supplementary Table S10 (PRD-MAPPO-shared in MPE spread; reads `runs/mpe/noop_spread.json`) |
| `kbs_fig_sens.py`, `kbs_tab_sens.py` | Supplementary Fig. S3 (decay start) and its values |
| `kbs_final_numbers.py`, `kbs_fin_summary.py` | paired differences quoted in the text |
| `kbs_tab_diag.py` | Table 1 (win rates under the batch controls and variance shares; prints the values) |

## License
Apache License 2.0 (`LICENSE`). `runs/smax/mappo_rnn_smax.py` and the two `mappo_homogenous_rnn_*.yaml` files are copied from
JaxMARL v0.0.7 (Apache-2.0, https://github.com/FLAIROx/JaxMARL), and `runs/smax/mappo_fed.py` and `runs/mpe/mappo_mpe.py` are
modified versions of its MAPPO code.
