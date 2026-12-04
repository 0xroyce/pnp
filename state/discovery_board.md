# Phase 2 Discovery Leaderboard (FunSearch / Exact Circuit & Identity Synthesis)

Total candidates evaluated: **12** (valid: **12**)

| Task | Baseline Score | Current Champion | Best Metric | Gain vs Seed | Evals |
|---|---|---|---|---|---|
| `t01_clique_xor_and` | `-163.1630` | **`-163.1630`** | nonlinear=163 (N6=59, N7=104), total=163 | `+0.0000` | 3 |
| `t02_bool_matmul_3x3` | `-45.0450` | **`-45.0450`** | nonlinear=45, xor=0, total=45 | `+0.0000` | 3 |
| `t03_goldreich_p5_distinguisher` | `0.0058` | **`0.0058`** | mean_adv=0.00582 (n10=0.0077, n12=0.0079, n14=0.0018) | `+0.0000` | 3 |
| `t04_ef_extension_synthesizer` | `1.1512` | **`1.1512`** | geomean_conf_reduction=1.151x ({'php8_7_0': 1.0, 'php8_7_1': 1.0, 'cc7_5_0': 1.089, 'cc7_5_1': 0.98, 'p5_unsat_0': 0.809, 'p5_unsat_1': 2.696}) | `+0.0000` | 3 |

## Recent Discoveries & Improvements

- **[gen 0 | `t01_clique_xor_and` | island 0]** score **`-163.1630`** (nonlinear=163 (N6=59, N7=104), total=163) — naive baseline constructor
- **[gen 0 | `t02_bool_matmul_3x3` | island 0]** score **`-45.0450`** (nonlinear=45, xor=0, total=45) — naive baseline constructor
- **[gen 0 | `t03_goldreich_p5_distinguisher` | island 0]** score **`0.0058`** (mean_adv=0.00582 (n10=0.0077, n12=0.0079, n14=0.0018)) — naive baseline constructor
- **[gen 0 | `t04_ef_extension_synthesizer` | island 0]** score **`1.1512`** (geomean_conf_reduction=1.151x ({'php8_7_0': 1.0, 'php8_7_1': 1.0, 'cc7_5_0': 1.089, 'cc7_5_1': 0.98, 'p5_unsat_0': 0.809, 'p5_unsat_1': 2.696})) — naive baseline constructor
