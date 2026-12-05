"""Build the appendix generation tables from the authoritative Section 5 JSON files."""
import argparse
import json
from pathlib import Path


def build(results, output):
    output.mkdir(parents=True, exist_ok=True)
    keys=['unguided','na_only_lam3','na_only_lam8','rfm_only_every_step','na_rfm','na_rfm_2048']
    quality={k:{x['name']:x for x in json.loads((results/k/'quality.json').read_text())['classes']} for k in keys}
    agg=json.loads((results/'summary.json').read_text())
    for metric in ['accuracy','fid']:
        lines=[]
        for name in quality[keys[0]]:
            values=[]
            for k in keys:
                v=quality[k][name].get(metric)
                if v is None:
                    v=agg.get(k,{}).get('per_class',{}).get(name,{}).get(metric)
                values.append(f'{v:.2f}' if v is not None else '--')
            lines.append(' & '.join([name,*values])+r' \\')
        (output/f'generation_{metric}_rows.tex').write_text('\n'.join(lines)+'\n')
    points=json.loads((results/'lambda_sweep.json').read_text())
    (output/'sweep_rows.tex').write_text(''.join(f"{x['lam']:g} & {x['acc']:.2f} & {x['fid']:.2f}"+r' \\'+'\n' for x in points))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "Report" / "extension")
    args = parser.parse_args()
    build(args.results, args.output)
