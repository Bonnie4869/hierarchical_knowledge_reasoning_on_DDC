"""Flat per-DDC-level Sinkhorn semantic-weight grid search on fixed centroid candidates."""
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
    ap.add_argument('--topk1', type=int, default=8)
    ap.add_argument('--topk', type=int, default=3, help='Ranking evaluation cutoff')
    ap.add_argument('--centroid-weights', type=float, nargs=3, required=True)
    ap.add_argument('--grid-divisions', type=int, default=20)
    ap.add_argument('--ranking', choices=['pure', 'fusion'], default='pure')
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
    w = np.asarray(args.centroid_weights)
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        ap.error('centroid weights must be finite, nonnegative, and have positive sum')
    w = w / w.sum()
    if not 1 <= args.topk <= args.topk1 or args.grid_divisions < 1 or args.reg <= 0:
        ap.error('Require 1 <= topk <= topk1, positive grid-divisions and reg')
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
        rows = store.db.execute('SELECT id,name,centroid FROM nodes WHERE level=? ORDER BY name,id', (args.dl,)).fetchall()
        if args.topk1 > len(rows):
            raise ValueError(f'Only {len(rows)} nodes at DL{args.dl}')
        names = [p.label(r[1]) for r in rows]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate node labels')
        refs = np.asarray([pickle.loads(r[2]) for r in rows])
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
                full = p.sides(r['semantic'], emb)
                q = p.centroids(full, emb.dim)
                norms = np.linalg.norm(refs, axis=2) * np.linalg.norm(q, axis=1)
                sim = np.divide(np.sum(refs * q, axis=2), norms, out=np.zeros_like(norms), where=norms > 0)
                coarse = (1 - np.clip(sim, -1, 1)) @ w
                selected = np.argsort(coarse, kind='stable')[:args.topk1]
                qs = p.sides(r['semantic'], emb, args.ot_max_terms)
                distances = []
                for index in selected:
                    rs = store.reference_sides(rows[index][0], args.ot_max_terms)
                    distances.append([None if a is None or b is None else float(p.transport(a, b, 'sinkhorn', args.reg, args.max_iter, args.tolerance, args.max_cells, args.ground_cost)) for a,b in zip(qs,rs)])
                rec = dict(id=r.get('id'), gold=gold, candidates=[names[i] for i in selected],
                           centroid_similarity=np.clip(1 - coarse[selected], 0, 1).tolist(), distances=distances)
                dest.write(json.dumps(rec, allow_nan=False) + '\n'); dest.flush()
                records.append(rec)
                print(f'Prepared OT distances: {len(records)} queries', flush=True)
        if not records:
            raise ValueError('No labeled queries')
        d = np.asarray([[[np.inf if v is None else v for v in row] for row in r['distances']] for r in records])
        targets = np.asarray([[g == r['gold'] for g in r['candidates']] for r in records])
        initial_hits = int(targets.any(axis=1).sum())
        cs = np.asarray([r['centroid_similarity'] for r in records])
        n = args.grid_divisions
        results = []
        for i in range(n+1):
            for j in range(n-i+1):
                weights = np.asarray([i,j,n-i-j], dtype=float) / n
                active = weights > 0
                score = np.sum(d[:,:,active] * weights[active], axis=2)
                if args.ranking == 'fusion':
                    score = 1 - cs / (1 + score)
                order = np.argsort(score, axis=1, kind='stable')
                def hits(k):
                    indices = order[:,:k]
                    valid = np.isfinite(np.take_along_axis(score, indices, axis=1))
                    return int((np.take_along_axis(targets, indices, axis=1) & valid).any(axis=1).sum())
                h = hits(args.topk)
                results.append(dict(noun_weight=float(weights[0]),pair_weight=float(weights[1]),triple_weight=float(weights[2]),
                    topk_hits=h, topk_overall=h/len(records), topk_given_initial=h/initial_hits if initial_hits else None,
                    top1_hits=hits(1),top3_hits=hits(min(3,args.topk1))))
        results.sort(key=lambda r:(-r['topk_hits'],-r['top3_hits'],-r['top1_hits'],r['noun_weight'],r['pair_weight']))
        with (out/'weight_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
        summary=dict(parameters=vars(args),setting='flat_all_nodes_centroid_shortlist_no_lookahead',
            tie_order='centroid shortlist order',labeled_queries=len(records),initial_hits=initial_hits,
            initial_recall=initial_hits/len(records),best=results[0],
            all_topk_ties=[r for r in results if r['topk_hits']==results[0]['topk_hits']])
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(dict(labeled_queries=len(records), initial_recall=summary['initial_recall'],best=results[0]),indent=2))
    finally:
        store.close()


if __name__ == '__main__':
    main()
