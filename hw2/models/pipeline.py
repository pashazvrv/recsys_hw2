"""Пайплайн из выполненного experiments.ipynb.

Запуск из корня репозитория: python hw2/models/pipeline.py
Данные скачиваются в hw2/data, результаты сохраняются в hw2/results.
"""

import matplotlib
matplotlib.use('Agg')


def main():
    # Ячейка 1 из experiments.ipynb
    import torch
    print('GPU:', torch.cuda.is_available())
    if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))

    # Ячейка 3 из experiments.ipynb
    from pathlib import Path
    import subprocess, tarfile, shutil

    ROOT = Path(__file__).resolve().parents[1]
    (ROOT / 'results').mkdir(exist_ok=True)
    DATA = ROOT / 'data'
    DATA.mkdir(parents=True, exist_ok=True)
    archive = ROOT / 'zen_dataset.tar.gz'
    if not (DATA / 'user_ratings.gz').exists():
        subprocess.run(['curl', '-L', '--fail', '--retry', '3',
                        'https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz',
                        '-o', str(archive)], check=True)
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in {'user_ratings.gz', 'item_meta.gz'}:
                    with tar.extractfile(member) as src, (DATA / name).open('wb') as dst:
                        shutil.copyfileobj(src, dst)
    print('Исходные данные:', [(p.name, p.stat().st_size) for p in DATA.iterdir()])

    # Ячейка 5 из experiments.ipynb
    import ast, csv, gzip, hashlib, heapq, random, re
    from collections import Counter, defaultdict
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display

    SEED, N_USERS, N_ITEMS = 42, 1000, 5000
    random.seed(SEED)
    np.random.seed(SEED)
    csv.field_size_limit(2**30)

    def stable_seed(value):
        return int(hashlib.sha256(f'{SEED}:{value}'.encode()).hexdigest()[:16], 16)

    def counts(text):
        return text.count(':'), len(re.findall(r':\s*1(?=\s*[,}])', text))

    def parse(text):
        result = {str(k): int(v) for k, v in ast.literal_eval(text).items()}
        assert set(result.values()) <= {0, 1}
        return result

    # Ячейка 7 из experiments.ipynb
    heap = []
    before = Counter()
    with gzip.open(DATA / 'user_ratings.gz', 'rt', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            nt, pt = counts(row['trainRatings'])
            ne, pe = counts(row['testRatings'])
            before.update(users=1, train=nt, train_positive=pt, test=ne, test_positive=pe)
            if pt < 10 or nt - pt < 10:
                continue
            before['eligible_users'] += 1
            priority = stable_seed(row['userId'])
            entry = (-priority, row['userId'], row['trainRatings'], row['testRatings'])
            if len(heap) < N_USERS:
                heapq.heappush(heap, entry)
            elif priority < -heap[0][0]:
                heapq.heapreplace(heap, entry)

    # Ячейка 9 из experiments.ipynb
    users = []
    for _, uid, train_text, test_text in sorted(heap, key=lambda x: x[1]):
        train, test = parse(train_text), parse(test_text)
        parts = [dict(), dict(), dict()]
        rng = np.random.default_rng(stable_seed('split:' + uid))
        for label in (0, 1):
            ids = sorted(k for k, v in train.items() if v == label)
            rng.shuffle(ids)
            n1, n2 = int(.6 * len(ids)), int(.2 * len(ids))
            for part, values in zip(parts, (ids[:n1], ids[n1:n1+n2], ids[n1+n2:])):
                part.update({item: label for item in values})
        assert not (set(parts[0]) & set(parts[1]) or set(parts[0]) & set(parts[2]) or set(parts[1]) & set(parts[2]))
        assert set().union(*parts) == set(train)
        users.append(dict(uid=uid, history=parts[0], fit=parts[1], val=parts[2], train=train, test=test))

    # Ячейка 11 из experiments.ipynb
    popularity = Counter(item for u in users for item, y in u['history'].items() if y == 1)
    chosen = set(sorted(popularity, key=lambda i: (-popularity[i], i))[:N_ITEMS])
    meta, original_ids = {}, set()
    with gzip.open(DATA / 'item_meta.gz', 'rt', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            item = str(row['itemId'])
            original_ids.add(item)
            if item in chosen:
                title = row['title'] or ''
                text = (title + '. ' + (row['content'] or '')).strip()
                if text:
                    meta[item] = (title, text[:1600])
    item_ids = sorted(meta)
    item_index = {item: i for i, item in enumerate(item_ids)}
    titles = [meta[i][0] for i in item_ids]
    texts = [meta[i][1] for i in item_ids]

    # Ячейка 13 из experiments.ipynb
    print('Исходные данные:', dict(before))
    display(pd.DataFrame([
        ['пользователи', before['users'], len(users)],
        ['объекты с метаданными', len(original_ids), len(item_ids)],
        ['обучающие оценки', before['train'], sum(len(u['train']) for u in users)],
        ['тестовые оценки', before['test'], sum(len(u['test']) for u in users)]
    ], columns=['Показатель', 'До отбора', 'После отбора']))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    balance = Counter(y for u in users for y in u['train'].values())
    ax[0].bar(['0', '1'], [balance[0], balance[1]]); ax[0].set_title('Обучающие оценки')
    ax[1].hist([len(u['history']) for u in users], bins=35); ax[1].set_title('Длина истории')
    ax[2].hist(list(popularity.values()), bins=35, log=True); ax[2].set_title('Популярность объектов')
    plt.tight_layout(); plt.savefig(ROOT / 'results' / 'data_distributions.png', dpi=150); plt.close()
    print('История / обучение / валидация:', {s: sum(len(u[s]) for u in users) for s in ['history','fit','val']})

    # Ячейка 18 из experiments.ipynb
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sentence_transformers import SentenceTransformer
    import torch

    N, K, M = len(item_ids), 40, 100
    anchors = []
    for u in users:
        available = sorted(item_index[i] for i,y in u['history'].items() if y == 1 and i in item_index)
        rng = np.random.default_rng(stable_seed('anchors:' + u['uid']))
        anchors.append(sorted(rng.choice(available, min(3, len(available)), replace=False).tolist()))
    all_anchors = sorted(set(a for values in anchors for a in values))

    # Ячейка 20 из experiments.ipynb
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=.8, max_features=60000, sublinear_tf=True)
    X = tfidf.fit_transform(texts).astype('float32')

    # Ячейка 22 из experiments.ipynb
    encoder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
                                  device='cuda' if torch.cuda.is_available() else 'cpu')
    encoder.max_seq_length = 64
    E = encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    print('Энкодер:', encoder.device, E.shape)

    # Ячейка 24 из experiments.ipynb
    rows, cols = [], []
    for uid, u in enumerate(users):
        items = sorted(item_index[i] for i,y in u['history'].items() if y == 1 and i in item_index)
        if len(items) > 40:
            rng = np.random.default_rng(stable_seed('graph:' + u['uid']))
            items = rng.choice(items, 40, replace=False).tolist()
        rows.extend([uid] * len(items)); cols.extend(items)
    H = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(users), N))
    G = (H.T @ H).tocsr()
    G.setdiag(0); G.data[G.data < 2] = 0; G.eliminate_zeros()
    for i in range(N):
        lo, hi = G.indptr[i:i+2]
        if hi-lo > 20:
            order = np.lexsort((G.indices[lo:hi], -G.data[lo:hi]))
            G.data[lo:hi][order[20:]] = 0
    G.eliminate_zeros()
    degree = np.asarray(G.sum(axis=1)).ravel()
    P = sparse.diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree>0)) @ G
    dangling = degree == 0

    # Ячейка 26 из experiments.ipynb
    def top_indices(scores, anchor, k=K):
        scores = np.asarray(scores).ravel().copy()
        scores[anchor] = -np.inf
        selected = np.argpartition(-scores, min(k,N-1)-1)[:min(k,N-1)]
        return sorted(selected, key=lambda i: (-scores[i], int(i)))

    candidates, source_scores = {}, {}
    for start in range(0, len(all_anchors), 32):

        batch = all_anchors[start:start+32]
        restart = np.zeros((N, len(batch)))
        restart[batch, np.arange(len(batch))] = 1
        v = restart.copy()
        for _ in range(30):
            v = .85 * (P.T @ v) + restart * (.15 + .85*v[dangling].sum(axis=0))
        lexical = (X[batch] @ X.T).toarray()
        semantic = E[batch] @ E.T
        for j,a in enumerate(batch):
            fused = defaultdict(float)
            sources = [top_indices(semantic[j],a), top_indices(lexical[j],a),
                       [i for i in top_indices(v[:,j],a) if v[i,j]>0]]
            for neighbours in sources:
                for rank,b in enumerate(neighbours,1): fused[int(b)] += 1/(60+rank)
            candidates[a] = sorted(fused, key=lambda b: (-fused[b],b))
            source_scores[a] = dict(fused)
    print('Источники: MiniLM, TF-IDF, PPR; рёбер графа:', G.nnz)
    print('Опорных объектов:', len(all_anchors), 'пар:', sum(map(len,candidates.values())))

    # Ячейка 27 из experiments.ipynb
    from catboost import CatBoostClassifier, CatBoostRanker, Pool
    from sklearn.metrics import precision_recall_curve, roc_auc_score

    rr, cc = [], []
    exposures = np.zeros(N)
    for uid,u in enumerate(users):
        for item,y in u['history'].items():
            if item in item_index:
                b = item_index[item]; exposures[b] += 1
                if y == 1: rr.append(uid); cc.append(b)
    A = sparse.csr_matrix((np.ones(len(rr)),(rr,cc)), shape=(len(users),N)).T.tocsr()
    pop = np.asarray(A.sum(axis=1)).ravel()

    def features(pairs):
        pairs = np.asarray(pairs, dtype=int).reshape(-1,2)
        result = []
        for lo in range(0,len(pairs),4096):
            a,b = pairs[lo:lo+4096].T
            shared = np.asarray(A[a].multiply(A[b]).sum(axis=1)).ravel()
            result.append(np.column_stack([
                np.einsum('ij,ij->i', E[a], E[b]),
                np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel(),
                shared / np.sqrt(np.maximum(1,pop[a]*pop[b])),
                np.log1p(np.minimum(pop[a],pop[b])),
                np.log1p(np.maximum(pop[a],pop[b]))
            ]))
        return np.vstack(result).astype('float32') if result else np.empty((0,5),dtype='float32')

    # Ячейка 29 из experiments.ipynb
    rng = np.random.default_rng(SEED)
    pairs = [(a,b) for a in all_anchors for b in candidates[a]]

    for a in all_anchors:
        pairs.extend((a,int(b)) for b in rng.choice(N,3,replace=False) if a != b)
    pairs = np.array(sorted(set(pairs)))
    F = features(pairs)
    shuffled = np.array(all_anchors); rng.shuffle(shuffled)
    n1,n2 = int(.7*len(shuffled)),int(.85*len(shuffled))
    anchor_split = {int(a): part for part,ids in enumerate([shuffled[:n1],shuffled[n1:n2],shuffled[n2:]]) for a in ids}
    part = np.array([anchor_split[int(a)] for a in pairs[:,0]])

    keep = np.array([b not in anchor_split or anchor_split[int(b)] == anchor_split[int(a)] for a,b in pairs])
    pairs,F,part = pairs[keep],F[keep],part[keep]

    lex_cut, semantic_cut = np.quantile(F[part==0,1],.6), np.quantile(F[part==0,0],.6)
    y_rel = ((F[:,1]>=lex_cut) & (F[:,0]>=semantic_cut)).astype(int)
    rel = CatBoostClassifier(iterations=200,depth=4,learning_rate=.07,random_seed=SEED,
                             loss_function='Logloss',verbose=False,thread_count=2,allow_writing_files=False)
    rel.fit(F[part==0],y_rel[part==0],eval_set=(F[part==1],y_rel[part==1]),early_stopping_rounds=25)

    # Ячейка 31 из experiments.ipynb
    pr,rc,ts = precision_recall_curve(y_rel[part==1],rel.predict_proba(F[part==1])[:,1])
    f1 = 2*pr[:-1]*rc[:-1]/np.maximum(1e-12,pr[:-1]+rc[:-1])
    threshold = float(ts[np.argmax(f1)])
    prob = rel.predict_proba(F[part==2])[:,1]
    kept = prob>=threshold
    display(pd.DataFrame([
        ['до фильтра',len(prob),float(y_rel[part==2].mean())],
        ['после фильтра',int(kept.sum()),float(y_rel[part==2][kept].mean()) if kept.any() else np.nan]
    ],columns=['Список размеченных пар','Количество','Доля релевантных по автоматической метке']))
    print('Порог по валидации:',threshold,'AUC на отложенных опорных объектах:',roc_auc_score(y_rel[part==2],prob))

    # Ячейка 32 из experiments.ipynb
    rel_lists = {}
    for a in all_anchors:
        ids = candidates[a]
        scores = rel.predict_proba(features([(a,b) for b in ids]))[:,1]
        rel_lists[a] = sorted([(b,float(s)) for b,s in zip(ids,scores) if s>=threshold],key=lambda t:(-t[1],t[0]))
    print('Средняя длина i2i до/после (включая пустые):',
          np.mean([len(candidates[a]) for a in all_anchors]),np.mean([len(rel_lists[a]) for a in all_anchors]))


    def pool_from_lists(user_anchors, lists, seen):
        scores = defaultdict(float)
        for a in user_anchors:
            for rank,b in enumerate(lists.get(a,[]),1):
                if item_ids[b] not in seen:
                    scores[b] += 1/(60+rank)
        return sorted(scores, key=lambda b:(-scores[b],b))

    # Ячейка 33 из experiments.ipynb
    def quality(recommendations, targets, k=10):
        if not targets: return np.nan,np.nan
        hits = np.array([item_ids[b] in targets for b in recommendations[:k]],dtype=float)
        dcg = np.sum(hits / np.log2(np.arange(len(hits))+2))
        ideal = np.sum(1/np.log2(np.arange(min(k,len(targets)))+2))
        return dcg/ideal, float(hits.sum()/len(targets))

    # Ячейка 34 из experiments.ipynb
    relevance_order = {a:[b for b,s in values] for a,values in rel_lists.items()}
    validation_recall = []
    for u,aa in zip(users,anchors):
        targets = {i for i,y in u['val'].items() if y==1} - set(u['history'])
        if not targets: continue
        before_pool = pool_from_lists(aa,candidates,set(u['history']))
        after_pool = pool_from_lists(aa,relevance_order,set(u['history']))
        validation_recall.append([quality(before_pool,targets,M)[1],quality(after_pool,targets,M)[1]])
    display(pd.DataFrame([np.mean(validation_recall,axis=0)],
        columns=[f'Recall@{M} до',f'Recall@{M} после']))
    print('Одна и та же когорта:',len(validation_recall),'пользователей; пустые пулы входят с нулём.')
    print('Validation-целей вне каталога:',sum(i not in item_index for u in users for i,y in u['val'].items() if y==1))
    # Доля связанных объектов именно в i2i-списках на отложенных anchors.
    holdout = np.where(part==2)[0]
    holdout = np.array([j for j in holdout if int(pairs[j,1]) in candidates[int(pairs[j,0])]])
    hp = rel.predict_proba(F[holdout])[:,1]
    print('Доля связанных в отложенных i2i до/после:',
          y_rel[holdout].mean(), y_rel[holdout][hp>=threshold].mean())

    # Ячейка 36 из experiments.ipynb
    def rank_features(pair_array):
        pair_array = np.asarray(pair_array,dtype=int).reshape(-1,2)
        base = features(pair_array)
        b = pair_array[:,1]
        return np.column_stack([base, np.log1p(pop[b]), np.log1p(exposures[b]),
                                (pop[b]+1)/(exposures[b]+2), rel.predict_proba(base)[:,1]])

    # Ячейка 38 из experiments.ipynb
    def build_groups(split_name):
        records = []
        total_groups = 0
        for uid,(u,aa) in enumerate(zip(users,anchors)):
            rng = np.random.default_rng(stable_seed(split_name+u['uid']))
            selected = []
            for label,limit in [(1,20),(0,40)]:
                ids = sorted(item_index[i] for i,y in u[split_name].items() if y==label and i in item_index)
                if ids: selected.extend(rng.choice(ids,min(limit,len(ids)),replace=False).tolist())
            for a in aa:
                group = total_groups; total_groups += 1
                for b in selected:
                    if a != b: records.append((group,uid,a,b,u[split_name][item_ids[b]]))
        frame = pd.DataFrame(records,columns=['group','user','anchor','candidate','target'])
        matrix = rank_features(frame[['anchor','candidate']].to_numpy())
        keep = matrix[:,-1] >= threshold
        frame = frame.loc[keep].copy(); matrix = matrix[keep]
        valid_groups = frame.groupby('group')['target'].nunique()
        valid_groups = set(valid_groups[valid_groups==2].index)
        keep = frame['group'].isin(valid_groups).to_numpy()
        print(split_name,': групп до фильтра',total_groups,', с обоими классами после',len(valid_groups),
              ', исключено',total_groups-len(valid_groups))
        return frame.loc[keep].reset_index(drop=True),matrix[keep]

    # Ячейка 40 из experiments.ipynb
    train_groups, train_X = build_groups('fit')
    val_groups, val_X = build_groups('val')
    assert len(train_groups)>0 and len(val_groups)>0, 'Недостаточно размеченных групп после фильтра'
    ranker = CatBoostRanker(iterations=250,depth=4,learning_rate=.05,loss_function='PairLogit',
                            eval_metric='NDCG:top=10',random_seed=SEED,verbose=False,
                            thread_count=2,allow_writing_files=False)
    ranker.fit(Pool(train_X,label=train_groups.target,group_id=train_groups.group),
               eval_set=Pool(val_X,label=val_groups.target,group_id=val_groups.group),early_stopping_rounds=30)

    # Ячейка 42 из experiments.ipynb
    def group_ndcg(frame,scores):
        frame = frame.assign(score=np.asarray(scores))
        values = []
        for _,g in frame.groupby('group',sort=False):
            g = g.sort_values(['score','candidate'],ascending=[False,True])
            y = g.target.to_numpy()
            k = min(10,len(y))
            discount = 1/np.log2(np.arange(k)+2)
            values.append(float(y[:k]@discount / (np.sort(y)[::-1][:k]@discount)))
        return np.mean(values)

    rank_comparison = pd.DataFrame({
        'Порядок':['релевантность','аттрактивность'],
        'NDCG@10':[group_ndcg(val_groups,val_X[:,-1]),group_ndcg(val_groups,ranker.predict(val_X))],
        'Групп':[val_groups.group.nunique()]*2, 'Пар':[len(val_groups)]*2})
    display(rank_comparison)

    # Ячейка 44 из experiments.ipynb
    attr_lists = {}
    for a, items in relevance_order.items():
        if not items:
            attr_lists[a] = []
            continue
        pair_array = np.array([(a, b) for b in items], dtype=int)
        scores = ranker.predict(rank_features(pair_array))
        order = sorted(range(len(items)), key=lambda j: (-scores[j], items[j]))
        attr_lists[a] = [items[j] for j in order]
        assert set(attr_lists[a]) == set(items)

    import json
    OUT = ROOT / 'results'
    OUT.mkdir(exist_ok=True)
    with (OUT/'i2i_lists.json').open('w') as f:
        json.dump({'relevance':relevance_order,'attractiveness':attr_lists},f)
    with (OUT/'i2i_lists.json').open() as f:
        saved = json.load(f)
    saved = {name:{int(a):values for a,values in lists.items()} for name,lists in saved.items()}
    popular_order = sorted(range(N),key=lambda b:(-pop[b],b))

    # Ячейка 46 из experiments.ipynb
    final_rows, recommendation_rows = [], []
    excluded_users = excluded_known_targets = total_targets = outside_targets = 0
    for uid,(u,aa) in enumerate(zip(users,anchors)):
        seen = set(u['train'])
        positives = {i for i,y in u['test'].items() if y==1}
        excluded_known_targets += len(positives & seen)
        targets = positives - seen
        if not targets:
            excluded_users += 1
            continue
        total_targets += len(targets)
        outside_targets += len(targets-set(item_index))
        pools = {'популярность':[b for b in popular_order if item_ids[b] not in seen]}
        pools.update({name:pool_from_lists(aa,lists,seen) for name,lists in saved.items()})
        assert set(pools['relevance']) == set(pools['attractiveness'])
        for name,pool in pools.items():
            assert not ({item_ids[b] for b in pool} & seen)
            ndcg,recall = quality(pool,targets)
            final_rows.append(dict(user=uid,variant=name,ndcg=ndcg,recall=recall,
                                   empty=int(not pool),pool_size=len(pool),
                                   missed_targets=len(targets-{item_ids[b] for b in pool})))
            for rank,b in enumerate(pool[:10],1):
                recommendation_rows.append(dict(user=uid,variant=name,rank=rank,item=item_ids[b],title=titles[b]))

    # Ячейка 47 из experiments.ipynb
    final_per_user = pd.DataFrame(final_rows)
    final_table = final_per_user.groupby('variant').agg(
        NDCG_at_10=('ndcg','mean'),Recall_at_10=('recall','mean'),
        users=('user','nunique'),empty_lists=('empty','sum'),
        mean_pool=('pool_size','mean'),missed_targets=('missed_targets','sum'))
    display(final_table)
    print('Исключено пользователей без целей:',excluded_users)
    print('Исключено уже известных положительных целей:',excluded_known_targets)
    print('Допустимых целей:',total_targets,'из них вне каталога:',outside_targets)
    print('Пользователей без опорных объектов:',sum(not aa for aa in anchors))
    final_table.to_csv(OUT/'final_metrics.csv')
    final_per_user.to_csv(OUT/'final_per_user.csv',index=False)
    pd.DataFrame(recommendation_rows).to_csv(OUT/'recommendations.csv',index=False)
    rank_comparison.to_csv(OUT/'ranking_comparison.csv',index=False)
    rel.save_model(str(OUT/'relevance.cbm'))
    ranker.save_model(str(OUT/'attractiveness.cbm'))
    print('Результаты сохранены:',OUT)

    # Ячейка 49 из experiments.ipynb
    # Численные выводы по фактически полученным результатам.
    r_before,r_after = np.mean(validation_recall,axis=0)
    print(f'Фильтр: Recall@{M} {r_before:.4f} -> {r_after:.4f}.')
    print(f'Средняя длина i2i: {np.mean([len(candidates[a]) for a in all_anchors]):.1f} -> '
          f'{np.mean([len(rel_lists[a]) for a in all_anchors]):.1f}.')
    print('Аттрактивность на одинаковых validation-группах:',rank_comparison[['Порядок','NDCG@10']].to_dict('records'))
    print('На тесте выигрыш по NDCG@10 относительно релевантности:',
          final_table.loc['attractiveness','NDCG_at_10']-final_table.loc['relevance','NDCG_at_10'])
    final_table[['NDCG_at_10','Recall_at_10']].plot.bar(figsize=(9,4),rot=0)
    plt.title('Персональные top-10: одинаковые пользователи и цели'); plt.tight_layout(); plt.savefig(ROOT / 'results' / 'final_metrics.png', dpi=150); plt.close()

    # Ячейка 51 из experiments.ipynb
    import importlib.metadata as md
    settings = dict(seed=SEED,users=N_USERS,catalog=N_ITEMS,anchors_per_user=3,k_per_source=K,
                    candidate_budget=M,text_max_chars=1600,encoder_max_tokens=64,
                    relevance_threshold=threshold,lexical_cut=float(lex_cut),semantic_cut=float(semantic_cut),
                    ppr_alpha=.85,ppr_steps=30,versions={name:md.version(name) for name in
                    ['numpy','pandas','scikit-learn','catboost','sentence-transformers','torch']})
    (OUT/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
    print('Параметры и версии сохранены в',OUT/'settings.json')


if __name__ == "__main__":
    main()
