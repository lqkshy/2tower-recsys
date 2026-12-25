import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

torch.manual_seed(0)
data = torch.load("prepared.pt")
train, test = data["train"], data["test"]
cats, n_users, n_items = data["categories"], data["n_users"], data["n_items"]

# ---- val split: 5% of train held out ----
perm = torch.randperm(len(train))
n_val = int(0.05 * len(train))
val = train[perm[:n_val]]
train = train[perm[n_val:]]

# keep only val pairs whose video is in the test video universe
val = val[torch.isin(val[:, 1], data["test_videos"])]
has_val = len(val) > 0

def mlp(inp):
    return nn.Sequential(nn.Linear(inp, 128), nn.ReLU(), nn.Linear(128, 64))

class TwoTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_id = nn.Embedding(n_users, 64)
        self.item_id = nn.Embedding(n_items, 64)
        self.user_net = mlp(64)
        self.item_net = mlp(64 + cats.shape[1])

    def users(self, u):
        return F.normalize(self.user_net(self.user_id(u)), dim=1)

    def items(self, i):
        x = torch.cat([self.item_id(i), cats[i]], dim=1)
        return F.normalize(self.item_net(x), dim=1)

model = TwoTower()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

counts = torch.bincount(train[:, 1], minlength=n_items).float()
log_q = torch.log((counts / len(train)).clamp(min=1e-9))

test_users = test[:, 0].unique()
videos = data["test_videos"]

def build_loved(pairs):
    loved = torch.zeros(n_users, n_items, dtype=torch.bool)
    loved[pairs[:, 0], pairs[:, 1]] = True
    return loved[test_users][:, videos]

loved_test = build_loved(test)

def measure(scores, loved, k=50):
    top = scores.topk(k).indices
    rel = loved.gather(1, top).float()
    hits = rel.sum(1)
    recall    = (hits / loved.sum(1).clamp(min=1)).mean().item()
    hitrate   = (hits > 0).float().mean().item()
    precision = hits.mean().item() / k
    disc = 1.0 / torch.log2(torch.arange(2, k + 2).float())
    dcg = (rel * disc).sum(1)
    n_loved = loved.sum(1).clamp(min=1, max=k)
    idcg = (disc[None, :] * (torch.arange(k)[None, :] < n_loved[:, None]).float()).sum(1)
    ndcg = (dcg / idcg).mean().item()
    pos = torch.where(rel.bool(), torch.arange(k)[None, :],
                      torch.full_like(rel, k, dtype=torch.long))
    first = pos.min(1).values
    mrr = torch.where(first < k, 1.0 / (first + 1).float(),
                      torch.zeros_like(first.float())).mean().item()
    return dict(recall=recall, hitrate=hitrate, precision=precision, ndcg=ndcg, mrr=mrr)

def fmt(d):
    return " ".join(f"{k}={v:.4f}" for k, v in d.items())

# Popular baseline, same metrics
popular = counts[videos].topk(50).indices
pop_scores = torch.zeros(len(test_users), len(videos))
pop_scores[:, popular] = 1.0
print("Popular  ->", fmt(measure(pop_scores, loved_test)))

# ---- train with logQ (USE_LOGQ True) or without (False) ----
USE_LOGQ = "--no-logq" not in sys.argv
EPOCHS = 30
best_state, best_ndcg = None, -1.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total, batches = 0.0, 0
    for idx in torch.randperm(len(train)).split(4096):
        u, i = train[idx, 0], train[idx, 1]
        scores = model.users(u) @ model.items(i).T / 0.1
        if USE_LOGQ:
            scores = scores - log_q[i]
        same = i[:, None] == i[None, :]
        same.fill_diagonal_(False)
        scores = scores.masked_fill(same, -1e9)
        loss = F.cross_entropy(scores, torch.arange(len(u)))
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item(); batches += 1

    model.eval()
    with torch.no_grad():
        s_test = model.users(test_users) @ model.items(videos).T
        m_test = measure(s_test, loved_test)
        if has_val:
            val_users = val[:, 0].unique()
            s_val = model.users(val_users) @ model.items(videos).T
            lv = torch.zeros(n_users, n_items, dtype=torch.bool)
            lv[val[:, 0], val[:, 1]] = True
            m_val = measure(s_val, lv[val_users][:, videos])
            print(f"Epoch {epoch}: loss {total/batches:.3f} | val ndcg {m_val['ndcg']:.4f} | test {fmt(m_test)}")
            if m_val["ndcg"] > best_ndcg:
                best_ndcg = m_val["ndcg"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            print(f"Epoch {epoch}: loss {total/batches:.3f} | test {fmt(m_test)}")

if best_state is not None:
    model.load_state_dict(best_state)
    print("Loaded best-val checkpoint")

torch.save(model.state_dict(), "model.pt" if USE_LOGQ else "model_nologq.pt")

with torch.no_grad():
    torch.save({"items": model.items(videos), "videos": videos},
               "vectors.pt" if USE_LOGQ else "vectors_nologq.pt")