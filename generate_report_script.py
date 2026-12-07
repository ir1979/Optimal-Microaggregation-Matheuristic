import csv
import os
from pathlib import Path

# Paths to the run_report.csv files to merge
files = [
    "output/run_report.csv",
    "results/integrated_results.csv",
]

data = {}
for file in files:
    if not os.path.exists(file):
        continue
    with open(file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row['dataset'], int(row['k']), row['ablation'])
            if key not in data:
                data[key] = row
            else:
                if float(row['sse']) < float(data[key]['sse']):
                    data[key] = row

datasets = ["Tarragona", "Census", "EIA"]
ks = sorted(list(set([k for d, k, a in data.keys()])))

summary_md = "## Summary of Information Loss (IL %)\n\n"
summary_md += "| Dataset | $k$ | Full | No CG | No High Order |\n"
summary_md += "|---|---|---|---|---|\n"

for d in datasets:
    for k in ks:
        full = data.get((d, k, 'full'), {}).get('il_pct', '-')
        nocg = data.get((d, k, 'no_cg'), {}).get('il_pct', '-')
        nohi = data.get((d, k, 'no_high_order'), {}).get('il_pct', '-')
        if full == '-' and nocg == '-' and nohi == '-':
            continue
        
        def fmt(v):
            if v == '-': return v
            return f"{float(v):.2f}"
            
        summary_md += f"| {d} | {k} | {fmt(full)} | {fmt(nocg)} | {fmt(nohi)} |\n"

detail_md = "## Detailed Results\n\n"
detail_md += "| Dataset | $k$ | Ablation | SSE | IL % | Runtime (s) | Accepted Moves | Columns Gen | ILP Improved? | Cert. Gap % | Solver Status |\n"
detail_md += "|---|---|---|---|---|---|---|---|---|---|---|\n"

for d in datasets:
    for k in ks:
        for a in ['full', 'no_cg', 'no_high_order']:
            row = data.get((d, k, a))
            if row:
                sse = f"{float(row['sse']):.2f}"
                il = f"{float(row['il_pct']):.2f}"
                runtime = f"{float(row['runtime_s']):.1f}"
                moves = row['accepted_moves']
                cols = row['columns_generated']
                ilp = "Yes" if row['ilp_improved_incumbent'] == "True" else "No"
                gap = f"{float(row['certified_gap_pct']):.2f}" if row['certified_gap_pct'] else "-"
                status = row['solver_status']
                detail_md += f"| {d} | {k} | {a} | {sse} | {il} | {runtime} | {moves} | {cols} | {ilp} | {gap} | {status} |\n"

with open("experiment_results.md", "w", encoding="utf-8") as f:
    f.write("# Optimal Microaggregation Experiment Results\n\n")
    f.write(summary_md)
    f.write("\n")
    f.write(detail_md)
