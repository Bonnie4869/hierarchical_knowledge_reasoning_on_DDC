"""Flat per-DDC-level pure Sinkhorn weight search across ALL nodes; no centroid retrieval."""
import argparse
import csv
import importlib.util
import json
import pickle
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ['store', 'queries', 'vectors', 'precomputed-ot', 'output']:
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--pipeline', default=str(Path(__file__).resolve().parents[1] / 'pipelines' / 'pipelines_gpu_precomputed.py'))
    ap.add_argument('--training', default=str(Path(__file__).resolve().parents[1] / 'preparation'))
    ap.add_argument('--vector-format', default='fasttext_vec')
    ap.add_argument('--dl', type=int, choices=[1, 2, 3], required=True)
    # All nodes at the selected DDC level are evaluated.
    ap.add_argument('--topk', type=int, default=3, help='Ranking evaluation cutoff')
    
    ap.add_argument('--grid-divisions', type=int, default=20)
    
    ap.add_argument('--reg', type=float, default=0.05)
    ap.add_argument('--ot-max-terms', type=int, default=1000)
    ap.add_argument('--max-cells', type=int, default=10000000)
    ap.add_argument('--max-iter', type=int, default=100000)
    ap.add_argument('--tolerance', type=float, default=1e-7)
    ap.add_argument('--ground-cost', default='cosine')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--ot-dtype', choices=['float64', 'float32'], default='float64')
    ap.add_argument('--sinkhorn-solver', choices=['sinkhorn', 'sinkhorn_log'], default='sinkhorn')
    args = ap.parse_args()
    if args.topk < 1 or args.grid_divisions < 1 or args.reg <= 0:
        ap.error('Require positive topk, grid-divisions and reg')
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('Choose a new output directory')
    spec = importlib.util.spec_from_file_location('weight_search_gpu_pipeline', args.pipeline)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    args.method = 'centroid_sinkhorn'
    p.configure_ot_device(args)
    store = p.Store(args.store)
    try:
        store.attach_precomputed(args.precomputed_ot, args.vectors, args.vector_format, args.ot_max_terms)
        emb = p.Embeddings(args.training, args.vectors, args.vector_format)
        rows = store.db.execute('SELECT id,name FROM nodes WHERE level=? ORDER BY name,id', (args.dl,)).fetchall()
        if args.topk > len(rows):
            raise ValueError(f'Only {len(rows)} nodes at DL{args.dl}')
        names = [p.label(r[1]) for r in rows]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate node labels')
        out.mkdir(parents=True)
        records, schemes = [], set()
        # Persist each completed query so interrupted OT preparation is inspectable.
        with open(args.queries, encoding='utf-8') as source, (out / 'components.jsonl').open('x', encoding='utf-8') as dest:
            for line in source:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw = r.get('gold', {}).get(str(args.dl))
                if raw is None or not p.label(raw):
                    continue
                schemes.add(r.get('weighting', 'legacy_tf'))
                if len(schemes) > 1:
                    raise ValueError('Mixed query weighting schemes')
                gold = p.label(raw)
                selected = range(len(rows))
                qs = p.sides(r['semantic'], emb, args.ot_max_terms)
                distances = []
                for index in selected:
                    rs = store.reference_sides(rows[index][0], args.ot_max_terms)
                    distances.append([None if a is None or b is None else float(p.transport(a, b, 'sinkhorn', args.reg, args.max_iter, args.tolerance, args.max_cells, args.ground_cost)) for a,b in zip(qs,rs)])
                rec = dict(id=r.get('id'), gold=gold, candidates=[names[i] for i in selected],
                           distances=distances)
                dest.write(json.dumps(rec, allow_nan=False) + '\n'); dest.flush()
                records.append(rec)
                print(f'Prepared OT distances: {len(records)} queries', flush=True)
        if not records:
            raise ValueError('No labeled queries')
        d = np.asarray([[[np.inf if v is None else v for v in row] for row in r['distances']] for r in records])
        targets = np.asarray([[g == r['gold'] for g in r['candidates']] for r in records])
        initial_hits = int(targets.any(axis=1).sum())
        n = args.grid_divisions
        results = []
        for i in range(n+1):
            for j in range(n-i+1):
                weights = np.asarray([i,j,n-i-j], dtype=float) / n
                active = weights > 0
                score = np.sum(d[:,:,active] * weights[active], axis=2)
                order = np.argsort(score, axis=1, kind='stable')
                def hits(k):
                    indices = order[:,:k]
                    valid = np.isfinite(np.take_along_axis(score, indices, axis=1))
                    return int((np.take_along_axis(targets, indices, axis=1) & valid).any(axis=1).sum())
                h = hits(args.topk)
                results.append(dict(noun_weight=float(weights[0]),pair_weight=float(weights[1]),triple_weight=float(weights[2]),
                    topk_hits=h, topk_overall=h/len(records), topk_given_label_present=h/initial_hits if initial_hits else None,
                    top1_hits=hits(1),top3_hits=hits(min(3,len(rows)))))
        results.sort(key=lambda r:(-r['topk_hits'],-r['top3_hits'],-r['top1_hits'],r['noun_weight'],r['pair_weight']))
        with (out/'weight_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
        summary=dict(parameters=vars(args),setting='flat_all_nodes_pure_sinkhorn_no_centroid_no_lookahead',
            tie_order='database node name/id order',labeled_queries=len(records),labels_present_in_model=initial_hits,
            label_coverage=initial_hits/len(records),best=results[0],
            all_topk_ties=[r for r in results if r['topk_hits']==results[0]['topk_hits']])
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(dict(labeled_queries=len(records), label_coverage=summary['label_coverage'],best=results[0]),indent=2))
    finally:
        store.close()


if __name__ == '__main__':
    main()
