| problem | result old→new | wall old/new (ms) | old−new | old peak (MiB) | new rss (MiB) | new cg (MiB) | new cg_status | new oom/kill/max |
|---|---|---|---|---|---|---|---|---|
| qcqp_ball_s1_b1000 | OK→OK | 142/35 | +107 | 13.00 | 12.09 | 0.00 | sampled | 0/0/0 |
| qcqp_ball_s1_b10000 | OK→OK | 163/63 | +100 | 13.00 | 12.01 | 4.05 | sampled | 0/0/0 |
| qcqp_ball_s1_b100000 | OK→OK | 2526/2458 | +68 | 50.58 | 50.57 | 48.30 | sampled | 0/0/0 |
| qcqp_ball_s2_b1000 | OK→OK | 122/33 | +89 | 12.88 | 11.88 | 0.00 | sampled | 0/0/0 |
| qcqp_ball_s2_b10000 | OK→OK | 162/56 | +106 | 13.12 | 12.02 | 3.98 | sampled | 0/0/0 |
| qcqp_ball_s2_b100000 | OK→OK | 2545/2464 | +81 | 52.14 | 52.14 | 49.90 | sampled | 0/0/0 |
| qcqp_portfolio_s1_b1000 | OK→OK | 123/34 | +89 | 13.00 | 12.09 | n/a | unobserved | None/None/None |
| qcqp_portfolio_s1_b10000 | OK→OK | 142/38 | +104 | 13.00 | 12.05 | 2.10 | sampled | 0/0/0 |
| qcqp_portfolio_s1_b100000 | OK→OK | 306/187 | +119 | 21.48 | 21.54 | 19.38 | sampled | 0/0/0 |
| qcqp_portfolio_s2_b1000 | OK→OK | 122/31 | +91 | 13.12 | 11.76 | n/a | unobserved | None/None/None |
| qcqp_portfolio_s2_b10000 | OK→OK | 142/26 | +116 | 13.00 | 12.01 | 2.58 | sampled | 0/0/0 |
| qcqp_portfolio_s2_b100000 | OK→OK | 285/180 | +105 | 21.48 | 21.59 | 19.38 | sampled | 0/0/0 |
| socp_ball_s1_b1000 | OK→OK | 122/34 | +88 | 13.00 | 12.09 | n/a | unobserved | None/None/None |
| socp_ball_s1_b10000 | OK→OK | 142/44 | +98 | 13.00 | 11.84 | 3.21 | sampled | 0/0/0 |
| socp_ball_s1_b100000 | OK→OK | 449/356 | +93 | 24.02 | 24.01 | 22.01 | sampled | 0/0/0 |
| socp_ball_s2_b1000 | OK→OK | 122/31 | +91 | 13.00 | 12.09 | n/a | unobserved | None/None/None |
| socp_ball_s2_b10000 | OK→OK | 162/39 | +123 | 12.75 | 12.09 | 2.45 | sampled | 0/0/0 |
| socp_ball_s2_b100000 | OK→OK | 428/339 | +89 | 24.14 | 24.26 | 22.10 | sampled | 0/0/0 |
| socp_portfolio_s1_b1000 | OK→OK | 122/34 | +88 | 13.00 | 11.84 | n/a | unobserved | None/None/None |
| socp_portfolio_s1_b10000 | OK→OK | 142/34 | +108 | 13.00 | 12.00 | 2.32 | sampled | 0/0/0 |
| socp_portfolio_s1_b100000 | OK→OK | 306/200 | +106 | 20.77 | 20.77 | 18.78 | sampled | 0/0/0 |
| socp_portfolio_s2_b1000 | OK→OK | 122/31 | +91 | 12.88 | 12.09 | n/a | unobserved | None/None/None |
| socp_portfolio_s2_b10000 | OK→OK | 142/27 | +115 | 12.75 | 12.00 | 2.57 | sampled | 0/0/0 |
| socp_portfolio_s2_b100000 | OK→OK | 305/195 | +110 | 20.89 | 20.89 | 18.65 | sampled | 0/0/0 |

objective 一致 24/24・result 一致 24/24 (同一 suite・同一バイナリ)。wall(old−new) min/med/max = 68/99/123 ms。oom_kill/attempts/max カウンタ observed 18/24 (いずれも 0 = 張力なし確認)、not-observed 6/24 (wall ≈30ms 台の超短 run: scope 生成 (≈30ms) より前に 対象が死ぬか初回サンプル前に reap され、cgroup 計器が間に合わない。旧ハーネスは同じ run に 122ms の wall を作って (実体は sleep) 観測していた — 水増しで得た「観測」と正直な「観測不能」の対比)。

注: cg=0.00 MiB + status=sampled の b1000 群は、scope 生成後の初回サンプルが solve_cbf exec の charge 前に落ちたための正直な lower bound (0 埋めでなく実測値)。
cg 値が new rss より大幅に小さい (b10000 で 2-5MiB vs 12MiB) のは設計通り: scope は systemd-run exec 以降 (timeout + solve_cbf) だけを内包し、fork 測量子 (python footprint ≈10MiB) は scope 外側。maxrss 側は E5 の footprint 伝播で ≈12MiB の下駄を 履くので、b1000 規模では cg ほうが solver 本体のメモリ実態に近い。旧ハーネスの 13.0MiB はこの 2 つの max で、どちらの物理量でもない値だった (混成 peak の実例)。
