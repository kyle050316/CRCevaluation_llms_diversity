"""Train several KGE model families on CoDEx-M (PyKEEN) and score the triple-classification pools.

The official CoDEx checkpoints (Dropbox) are no longer downloadable, so the families are retrained here:
RESCAL, TransE, DistMult, ComplEx, RotatE, TuckER, ConvE.  Each model is trained on train.txt only,
early-stopped on valid link prediction, then scores every triple of the valid and test pools
(positives + CoDEx hard negatives).  No pool label is used anywhere in training.

usage (on the Colab VM): python train_kge.py DATA_DIR OUT_DIR MODEL [MODEL ...]   (EPOCHS env caps epochs)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

DATA, OUT, MODELS = sys.argv[1], sys.argv[2], sys.argv[3:]
CAP = int(os.environ.get("EPOCHS", "0")) or None
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

tr = TriplesFactory.from_path(f"{DATA}/train.txt", create_inverse_triples=True)
kw = dict(entity_to_id=tr.entity_to_id, relation_to_id=tr.relation_to_id, create_inverse_triples=True)
va = TriplesFactory.from_path(f"{DATA}/valid.txt", **kw)
te = TriplesFactory.from_path(f"{DATA}/test.txt", **kw)

LCWA_CE = dict(training_loop="lcwa", loss="crossentropy")
LCWA_BCE = dict(training_loop="lcwa", loss="bcewithlogits")
SLCWA = dict(training_loop="slcwa", loss="nssa", loss_kwargs=dict(margin=9.0, adversarial_temperature=1.0),
             negative_sampler="basic", negative_sampler_kwargs=dict(num_negs_per_pos=64))
CFG = {
    "RESCAL": dict(model_kwargs=dict(embedding_dim=128, entity_initializer="xavier_normal_",
                                      relation_initializer="xavier_normal_", regularizer="lp",
                                      regularizer_kwargs=dict(weight=1e-4, p=2.0, normalize=True)),
                   lr=1e-3, epochs=100, bs=1024, **LCWA_CE),   # PyKEEN's default Lp weight 10 collapses RESCAL
    "TransE": dict(model_kwargs=dict(embedding_dim=256, scoring_fct_norm=1), lr=1e-3, epochs=200, bs=1024, **SLCWA),
    "DistMult": dict(model_kwargs=dict(embedding_dim=256), lr=1e-3, epochs=100, bs=1024, **LCWA_CE),
    "ComplEx": dict(model_kwargs=dict(embedding_dim=256, entity_initializer="xavier_normal_",
                                       relation_initializer="xavier_normal_"), lr=1e-3, epochs=100, bs=1024, **LCWA_CE),
    "RotatE": dict(model_kwargs=dict(embedding_dim=256), lr=1e-3, epochs=200, bs=1024, **SLCWA),
    "TuckER": dict(model_kwargs=dict(embedding_dim=200, relation_dim=200), lr=1e-3, epochs=100, bs=256,   # bs 1024 OOMs on an L4 (24 GB)
                   label_smoothing=0.1, **LCWA_BCE),
    "ConvE": dict(model_kwargs=dict(embedding_dim=200), lr=1e-3, epochs=100, bs=256, label_smoothing=0.1,
                  **LCWA_BCE),
}


def pool(split):
    a = pd.read_csv(f"{DATA}/{split}.txt", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
    b = pd.read_csv(f"{DATA}/{split}_negatives.txt", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
    a["label"], b["label"] = 1, 0
    df = pd.concat([a, b], ignore_index=True)
    df["split"] = split
    return df


pools = pd.concat([pool("valid"), pool("test")], ignore_index=True)
hi = pools.h.map(tr.entity_to_id)
ri = pools.r.map(tr.relation_to_id)
ti = pools.t.map(tr.entity_to_id)
known = hi.notna() & ri.notna() & ti.notna()
print("pool rows", len(pools), "unmappable", int((~known).sum()), flush=True)
hrt = torch.tensor(np.column_stack([hi[known], ri[known], ti[known]]).astype(np.int64))

for name in MODELS:
    c = dict(CFG[name])
    t0 = time.time()
    epochs = c.pop("epochs")
    epochs = min(epochs, CAP) if CAP else epochs
    lr, bs, ls = c.pop("lr"), c.pop("bs"), c.pop("label_smoothing", None)
    tk = dict(num_epochs=epochs, batch_size=bs, use_tqdm=False)
    if ls:
        tk["label_smoothing"] = ls
    res = pipeline(training=tr, validation=va, testing=te, model=name, optimizer="adam", optimizer_kwargs=dict(lr=lr),
                   training_kwargs=tk, stopper="early",
                   stopper_kwargs=dict(frequency=10, patience=3, relative_delta=0.002),
                   evaluation_kwargs=dict(batch_size=256, use_tqdm=False, additional_filter_triples=[va.mapped_triples]),
                   random_seed=0, device=dev, **c)
    model = res.model
    model.eval()
    with torch.no_grad():
        sc = torch.cat([model.predict_hrt(hrt[i:i + 4096].to(dev)).view(-1).cpu()
                        for i in range(0, len(hrt), 4096)]).numpy()
    out = pools.copy()
    out["score"] = np.nan
    out.loc[known, "score"] = sc
    out.to_csv(f"{OUT}/{name}_pool_scores.csv", index=False)
    mr = res.metric_results
    info = dict(model=name, epochs_run=len(res.losses), minutes=(time.time() - t0) / 60,
                test_mrr=float(mr.get_metric("both.realistic.inverse_harmonic_mean_rank")),
                test_hits10=float(mr.get_metric("both.realistic.hits_at_10")),
                losses=[round(float(x), 4) for x in res.losses[:3] + res.losses[-3:]])
    json.dump(info, open(f"{OUT}/{name}_info.json", "w"))
    print("DONE", info, flush=True)
    del res, model
    torch.cuda.empty_cache()
print("ALL KGE DONE", flush=True)
