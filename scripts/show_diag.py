import json, sys
R = json.load(open(sys.argv[1]))
M = ["chapman", "z4", "oracle_soft", "oracle_strat", "lp", "z4lp", "lp_strat"]
print("gap closed (% of full-run count - observed); values: mean estimate")
for r in R:
    s = " ".join(f"{k}={r[k]:6.0f}({100*r[k+'_gap']:4.0f}%)" if r.get(k + "_gap") is not None else f"{k}=   -  " for k in M if k in r)
    extra = f" auc_lp={r['auc_lp']:.2f} rho_tok={r['spearman_lp_tok_vs_logcount']:.2f} rho_sum={r['spearman_lp_sum_vs_logcount']:.2f}" if "auc_lp" in r else ""
    print(f"{r['q']} {r['mapping']} {r['model']:8s} B={r['B']:4d} ref={r['N_ref']:4d} obs={r['obs']:5.1f} | {s}{extra}")
