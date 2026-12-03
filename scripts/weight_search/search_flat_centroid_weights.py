"""Search semantic weights for flat DL1/DL2/DL3 centroid Top-k retrieval."""
import argparse
import csv
import importlib.util
import json
import pickle
import sqlite3
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pipeline', default=str(Path(__file__).resolve().parents[1] / 'pipelines' / 'pipelines.py'))
    ap.add_argument('--store', required=True)
    ap.add_argument('--queries', required=True)
    ap.add_argument('--training', default=str(Path(__file__).resolve().parents[1] / 'preparation'))
    ap.add_argument('--vectors', required=True)
    ap.add_argument('--vector-format', default='fasttext_vec')
    ap.add_argument('--dl', type=int, choices=[1, 2, 3], required=True)
    ap.add_argument('--topk', type=int, required=True)
    ap.add_argument('--grid-divisions', type=int, default=10, help='10 gives step 0.1; 20 gives step 0.05')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    if args.topk < 1 or args.grid_divisions < 1:
        ap.error('topk and grid-divisions must be positive')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name in ['weight_results.csv', 'summary.json', 'centroid_distances.npz']:
        if (out / name).exists():
            raise FileExistsError(f'Choose a new output directory: {out}')
    spec = importlib.util.spec_from_file_location('centroid_search_pipeline', args.pipeline)
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    with sqlite3.connect(Path(args.store).resolve().as_uri() + '?mode=ro', uri=True) as db:
        nodes = db.execute('SELECT name,centroid FROM nodes WHERE level=? ORDER BY name,id', (args.dl,)).fetchall()
    if not nodes or args.topk > len(nodes):
        raise ValueError(f'DL{args.dl} has {len(nodes)} nodes; topk must not exceed this count')
    names = [pipeline.label(row[0]) for row in nodes]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate category names at the selected level')
    references = np.asarray([pickle.loads(row[1]) for row in nodes], dtype=np.float64)
    embeddings = pipeline.Embeddings(args.training, args.vectors, args.vector_format)
    distances, targets, ids = [], [], []
    skipped = absent = 0
    schemes = set()
    with open(args.queries, encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            raw = r.get('gold', {}).get(str(args.dl))
            gold = pipeline.label(raw) if raw is not None else None
            if gold is None or gold == '':
                skipped += 1
                continue
            target = names.index(gold) if gold in names else -1
            absent += target < 0
            q = pipeline.centroids(pipeline.sides(r['semantic'], embeddings), embeddings.dim)
            norms = np.linalg.norm(references, axis=2) * np.linalg.norm(q, axis=1)
            sim = np.divide(np.sum(references * q, axis=2), norms, out=np.zeros_like(norms), where=norms > 0)
            distances.append(1 - np.clip(sim, -1, 1))
            targets.append(target)
            ids.append(str(r.get('id', len(ids))))
            schemes.add(r.get('weighting', 'legacy_tf'))
            if len(ids) % 100 == 0:
                print(f'Prepared {len(ids)} queries', flush=True)
    if not distances or len(schemes) != 1:
        raise ValueError('No labeled queries, or mixed query weighting schemes')
    d = np.asarray(distances)
    targets = np.asarray(targets)
    np.savez_compressed(out / 'centroid_distances.npz', distances=d, targets=targets,
                        node_names=np.asarray(names), query_ids=np.asarray(ids))
    results = []
    n = args.grid_divisions
    for i in range(n + 1):
        for j in range(n - i + 1):
            w = np.asarray([i, j, n - i - j], dtype=float) / n
            scores = d @ w
            # Stable ordering preserves database name/id order for tied scores.
            order = np.argsort(scores, axis=1, kind='stable')
            def hits(k):
                return int(np.any(order[:, :k] == targets[:, None], axis=1).sum())
            h = hits(args.topk)
            results.append(dict(noun_weight=float(w[0]), pair_weight=float(w[1]), triple_weight=float(w[2]),
                                topk_hits=h, topk_hit_rate=h / len(targets),
                                top1_hits=hits(1), top3_hits=hits(min(3, len(names)))))
    results.sort(key=lambda r: (-r['topk_hits'], -r['top3_hits'], -r['top1_hits'], r['noun_weight'], r['pair_weight']))
    with (out / 'weight_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    best = results[0]
    tied = [r for r in results if r['topk_hits'] == best['topk_hits']]
    summary = dict(dl=args.dl, topk=args.topk, labeled_queries=len(targets), nodes=len(names),
                   missing_labels_skipped=skipped, gold_not_in_model=absent,
                   setting='flat_all_nodes_no_hierarchy_no_lookahead_no_ot',
                   grid_divisions=n, tested_weights=len(results), query_weighting=list(schemes)[0],
                   selection='maximize topk hits; break ties by top3 hits, then top1 hits',
                   best=best, all_topk_ties=tied, parameters=vars(args))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'all_topk_ties'}, indent=2), flush=True)
    print(f'{len(tied)} weights tie for the highest Top-{args.topk} hit rate; see summary.json')


if __name__ == '__main__':
    main()
