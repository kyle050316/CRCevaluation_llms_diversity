"""Train a KGE model on the PrimeKG training graph and rank candidate diseases for held-out drugs (Colab GPU).

usage: python kge_train.py MODEL OUT_JSON [EPOCHS]
MODEL in {RotatE, ComplEx, TransE, DistMult}; writes {drug: [[disease_node, score], ...top 50]}
"""
import gzip
import json
import sys
import time

import numpy as np
import torch
from pykeen.triples import TriplesFactory

name, out = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
import pandas as pd
rows = pd.read_csv("train.tsv.gz", sep="\t", header=None, dtype=str).values.astype(object)
tf = TriplesFactory.from_labeled_triples(rows, create_inverse_triples=False)
del rows
print(name, "triples", tf.num_triples, "entities", tf.num_entities, "relations", tf.num_relations, flush=True)
t0 = time.time()
from pykeen.models import model_resolver
from pykeen.training import SLCWATrainingLoop
from pykeen.losses import loss_resolver
extra = {"entity_initializer": "xavier_normal_", "relation_initializer": "xavier_normal_"} if name == "ComplEx" else {}
model = model_resolver.make(name, triples_factory=tf, embedding_dim=256, random_seed=0,
                            loss=loss_resolver.make("NSSALoss" if name == "RotatE" else "SoftplusLoss"), **extra).to("cuda")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loop = SLCWATrainingLoop(model=model, triples_factory=tf, optimizer=opt, negative_sampler="basic",
                         negative_sampler_kwargs={"num_negs_per_pos": 32})
losses = loop.train(triples_factory=tf, num_epochs=epochs, batch_size=8192, use_tqdm=False)
print("losses", [round(x, 4) for x in losses[:: max(1, epochs // 10)]], "time %.0fs" % (time.time() - t0), flush=True)
held = json.load(open("heldout.json"))
e2i, r2i = tf.entity_to_id, tf.relation_to_id
cand = [c for c in held["candidates"] if c in e2i]
cid = torch.tensor([e2i[c] for c in cand], device="cuda")
rid = r2i["indication"]
model.eval()
outd = {}
with torch.no_grad():
    for d in held["heldout"]:
        k = "drug:" + d
        if k not in e2i:
            continue
        hrt = torch.stack([torch.full_like(cid, e2i[k]), torch.full_like(cid, rid), cid], dim=1)
        s = model.score_hrt(hrt).view(-1).float().cpu().numpy()
        top = np.argsort(-s)[:50]
        outd[d] = [[cand[i], float(s[i])] for i in top]
json.dump(outd, open(out, "w"))
print("KGE DONE", name, len(outd), flush=True)
