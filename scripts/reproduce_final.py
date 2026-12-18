#!/usr/bin/env python
"""Reproduce the final Kaggle submission (Step 5: stage 1 + DeBERTa-v3-base cross-encoder, beta = 1).

Default (CPU, a few minutes):
  1. Rebuild stage 1 for every test query from the saved retrieval outputs of Steps 2-4
     (BM25 metadata/review lists, dense metadata/review lists, category probabilities)
     and check it against the stage-1 lists saved by Step 5.
  2. Rank the stage-1 top-50 by z(CE) + beta * z(stage 1) using the saved cross-encoder scores.
  3. Write submissions/<student_id>_final.csv and compare it with the submission saved by Step 5.

--rescore (GPU, ~1.5 h on an L4): recompute the cross-encoder scores for all 19,858 x 50 test pairs
with the saved test checkpoint instead of reading them from disk, then do step 2-3.

Usage:
  python scripts/reproduce_final.py --data_dir data [--rescore] [--student_id 2024320328]
"""
import argparse, json, os, re, sys, time
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--data_dir', default='data')
p.add_argument('--student_id', default='2024320328')
p.add_argument('--ce_tag', default='deberta-v3-base')
p.add_argument('--rescore', action='store_true', help='recompute cross-encoder scores with the saved checkpoint (GPU)')
p.add_argument('--out_dir', default='submissions')
args = p.parse_args()

D = args.data_dir
S2, S3, S4, S5 = (os.path.join(D, f'step{i}_outputs') for i in (2, 3, 4, 5))
TOPK = 100
t_start = time.time()

def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def log(msg):
    print(f'[{time.time() - t_start:6.0f}s] {msg}', flush=True)

catalog = load_json(os.path.join(D, 'catalog.json'))
test = load_json(os.path.join(D, 'test_queries.json'))
cat_ids = np.array([r['item_id'] for r in catalog])
TEST_QIDS = [q['query_id'] for q in test]
ce_cfg = load_json(os.path.join(S5, 'ce_config.json'))
cfg4 = load_json(os.path.join(S4, 'category_config.json'))
BETA, K = float(ce_cfg['beta']), int(ce_cfg['rerank_k'])
log(f'cross-encoder {ce_cfg["ce_model"]} | beta={BETA} | rerank top-{K}')

# ---------------------------------------------------------------------------------------------
# 1. Stage 1 (identical to Step 4 / Step 5 section 2)
# ---------------------------------------------------------------------------------------------
TAX = [l.strip() for l in open(os.path.join(D, 'category_taxonomy.txt'), encoding='utf-8') if l.strip()]
TAX_PATHS = [tuple(x.strip() for x in t.split('>')) for t in TAX]
N_LEVELS = max(len(x) for x in TAX_PATHS)
LEVEL_M = []
for l in range(N_LEVELS):
    prefixes = sorted({x[:l + 1] for x in TAX_PATHS}); pidx = {x: j for j, x in enumerate(prefixes)}
    M = np.zeros((len(TAX), len(prefixes)), np.float32)
    for c, x in enumerate(TAX_PATHS): M[c, pidx[x[:l + 1]]] = 1
    LEVEL_M.append(M)

def build_table(lists):
    names = list(lists); nq = lists[names[0]][0].shape[0]
    cands = []
    for i in range(nq):
        seen = {}
        for n in names:
            for x in lists[n][0][i]: seen.setdefault(int(x), None)
        cands.append(list(seen))
    U = max(len(c) for c in cands)
    cand = np.full((nq, U), -1, np.int64)
    rank = {n: np.full((nq, U), np.inf, np.float32) for n in names}
    score = {n: np.full((nq, U), np.nan, np.float32) for n in names}
    for i, c in enumerate(cands):
        cand[i, :len(c)] = c
        pos = {x: j for j, x in enumerate(c)}
        for n in names:
            I, S = lists[n]; cols = [pos[int(x)] for x in I[i]]
            rank[n][i, cols] = np.arange(1, I.shape[1] + 1); score[n][i, cols] = S[i]
    return {'cand': cand, 'rank': rank, 'score': score, 'top': {n: lists[n][1] for n in names}}

def base_scores(tab, method, w, k0=0, T_rev=10, T_meta=TOPK):
    s = np.zeros(tab['cand'].shape, np.float32)
    for n, wn in w.items():
        if wn == 0 or n not in tab['rank']: continue
        if method == 'rrf':
            s += wn / (k0 + tab['rank'][n])
        else:
            S = tab['top'][n]; T = min(T_meta if n.endswith('meta') else T_rev, S.shape[1])
            hi, lo = S[:, :1], S[:, T - 1:T]
            v = (tab['score'][n] - lo) / np.maximum(hi - lo, 1e-9)
            s += wn * np.nan_to_num(np.clip(v, 0, 1), nan=0.0)
    s[tab['cand'] < 0] = -np.inf
    return s

def agreement(cand, Q, P_prod, bs=256):
    Ql = [Q @ M for M in LEVEL_M]; Pl = [P_prod @ M for M in LEVEL_M]
    out = np.zeros(cand.shape + (N_LEVELS,), np.float32); safe = np.where(cand < 0, 0, cand)
    for s in range(0, cand.shape[0], bs):
        for l in range(N_LEVELS):
            out[s:s + bs, :, l] = np.einsum('qk,quk->qu', Ql[l][s:s + bs], Pl[l][safe[s:s + bs]])
    out[cand < 0] = 0
    return out

def cat_term(agr, transform, lam):
    lam = np.asarray(lam, np.float32)[:N_LEVELS]
    return (agr * lam).sum(-1) if transform == 'lin' else (np.log(agr + 1e-3) * lam).sum(-1)

BF, CT = cfg4['base_fusion'], cfg4['category_term']
ct2, ct3 = np.load(os.path.join(S2, 'candidates_test.npz')), np.load(os.path.join(S3, 'candidates_test_dense.npz'))
assert list(ct2['query_ids']) == TEST_QIDS and list(ct3['query_ids']) == TEST_QIDS
lists = {'bm25_meta': (ct2['meta_I'], ct2['meta_S']), 'bm25_rev': (ct2['rev_I'], ct2['rev_S']),
         'dense_meta': (ct3['dmeta_I'], ct3['dmeta_S']), 'dense_rev': (ct3['drev_I'], ct3['drev_S'])}
Q_T = np.load(os.path.join(S4, 'cat_probs_queries.npz'))['Q_T'].astype(np.float32)
P_T = np.load(os.path.join(S4, 'cat_probs_products_test.npy')).astype(np.float32)
tab = build_table(lists)
s1 = base_scores(tab, BF['method'], BF['params']['w'], **{k: v for k, v in BF['params'].items() if k != 'w'})
s1 = s1 + CT['w'] * cat_term(agreement(tab['cand'], Q_T, P_T), CT['transform'], CT['lambdas'])
order = np.argsort(-s1, axis=1, kind='stable')[:, :K]
S1_I, S1_S = np.take_along_axis(tab['cand'], order, 1), np.take_along_axis(s1, order, 1)
log(f'stage 1 rebuilt for {len(TEST_QIDS):,} test queries ({BF["method"]} {BF["params"]} + category {CT["transform"]} '
    f'{CT["levels"]} w={CT["w"]})')

saved = np.load(os.path.join(S5, f'ce_scores_{args.ce_tag}.npz'))
assert list(saved['test_query_ids']) == TEST_QIDS
same = np.mean((saved['T_I'] == S1_I).all(1))
log(f'stage-1 top-{K} identical to the lists saved by Step 5 for {same:.2%} of queries')
if same < 0.999:
    print('WARNING: rebuilt stage 1 differs from Step 5 — check that step2..step5 outputs come from the same run.')

# ---------------------------------------------------------------------------------------------
# 2. Cross-encoder scores: saved (default) or recomputed with the saved checkpoint (--rescore)
# ---------------------------------------------------------------------------------------------
if not args.rescore:
    CE = saved['T_ce']
    log('using the cross-encoder scores saved by Step 5 (pass --rescore to recompute them on a GPU)')
else:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = dev.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    ckpt = os.path.join(S5, f'ckpt_test_{args.ce_tag}', 'last')
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=1).float().to(dev).eval()
    use_tt = (getattr(model.config, 'type_vocab_size', 0) or 0) > 1
    REV_TOK, DOC_TOK, MAX_LEN, EVAL_BS = ce_cfg['rev_tok'], ce_cfg['doc_tok'], 512, 256
    _BR = re.compile(r'<br\s*/?>', re.I); _VID = re.compile(r'\[\[VIDEOID:[^\]]*\]\]'); _WS = re.compile(r'\s+')
    def as_text(x):
        if x is None: return ''
        if isinstance(x, (list, tuple)): return ' '.join(as_text(t) for t in x)
        return str(x)
    def clean(t): return _WS.sub(' ', _VID.sub(' ', _BR.sub(' ', as_text(t)))).strip()
    def doc_text(r):
        head = ' . '.join(x for x in (clean(r.get('title')), clean(r.get('store'))) if x)
        body = clean(as_text(r.get('features')) + ' ' + as_text(r.get('description'))[:3000])
        return f'{head} . {body[:2500]}'
    def tok_ids(texts, max_len, bs=4096):
        out = []
        for s in range(0, len(texts), bs):
            out += tok(texts[s:s + bs], add_special_tokens=False, truncation=True, max_length=max_len)['input_ids']
        return out
    DOC_IDS = tok_ids([doc_text(r) for r in catalog], DOC_TOK)
    REV_IDS = [tok_ids([clean(r.get('text')) or '.' for r in q['reviews']], REV_TOK) for q in test]
    JOIN = tok(' |', add_special_tokens=False)['input_ids']
    MAX_Q = MAX_LEN - DOC_TOK - 3
    def query_ids(i):
        out = []
        for ids in REV_IDS[i]:
            if out: out += JOIN
            out += ids
        return out[:MAX_Q]
    log(f'tokenized; scoring {len(TEST_QIDS) * K:,} pairs on {dev}')
    CE = np.zeros((len(TEST_QIDS), K), np.float32)
    with torch.no_grad():
        for c0 in range(0, len(TEST_QIDS), 2000):
            c1 = min(len(TEST_QIDS), c0 + 2000)
            qt = {i: query_ids(i) for i in range(c0, c1)}
            pairs = [(i, j) for i in range(c0, c1) for j in range(K)]
            lens = np.array([len(qt[i]) + len(DOC_IDS[int(S1_I[i, j])]) for i, j in pairs])
            for s in range(0, len(pairs), EVAL_BS):
                batch = [pairs[o] for o in np.argsort(-lens, kind='stable')[s:s + EVAL_BS]]
                seqs = [([tok.cls_token_id] + qt[i] + [tok.sep_token_id] + DOC_IDS[int(S1_I[i, j])] + [tok.sep_token_id],
                         len(qt[i]) + 2) for i, j in batch]
                L = max(len(x) for x, _ in seqs)
                ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(seqs), L), dtype=torch.long); tt = torch.zeros_like(mask)
                for b, (x, n1) in enumerate(seqs):
                    ids[b, :len(x)] = torch.as_tensor(x); mask[b, :len(x)] = 1; tt[b, n1:len(x)] = 1
                kw = {'input_ids': ids.to(dev), 'attention_mask': mask.to(dev)}
                if use_tt: kw['token_type_ids'] = tt.to(dev)
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(**kw).logits[:, 0].float().cpu().numpy()
                for (i, j), v in zip(batch, out): CE[i, j] = v
            log(f'  scored {c1:,}/{len(TEST_QIDS):,} queries')
    corr = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(CE[:500], saved['T_ce'][:500])])
    log(f'recomputed CE scores vs saved: mean per-query correlation {corr:.4f} (GPU kernels are not bit-exact)')

# ---------------------------------------------------------------------------------------------
# 3. Final ranking and submission
# ---------------------------------------------------------------------------------------------
def zs(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
final = np.take_along_axis(S1_I, np.argsort(-(zs(CE) + BETA * zs(S1_S)), axis=1, kind='stable'), 1)

ITEM_COLS = [f'item_id_{k}' for k in range(1, 11)]
sub = pd.DataFrame([list(cat_ids[row[:10]]) for row in final], columns=ITEM_COLS)
sub.insert(0, 'query_id', TEST_QIDS)
assert len(sub) == len(test) and all(len(set(r)) == 10 for r in sub[ITEM_COLS].values)
os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, f'{args.student_id}_final.csv')
sub.to_csv(out, index=False)
log(f'wrote {out} {sub.shape}')

ref_path = os.path.join(S5, re.sub(r'[^A-Za-z0-9_.]+', '_', f'ce_{args.ce_tag}_beta{BETA}') + '.csv')
if os.path.exists(ref_path):
    ref = pd.read_csv(ref_path)
    same_rows = (ref[ITEM_COLS].values == sub[ITEM_COLS].values).all(1).mean()
    same_sets = np.mean([set(a) == set(b) for a, b in zip(ref[ITEM_COLS].values, sub[ITEM_COLS].values)])
    log(f'vs the submitted file {os.path.basename(ref_path)} (Kaggle public 0.79383): identical rows {same_rows:.2%}, '
        f'identical top-10 sets {same_sets:.2%}')
