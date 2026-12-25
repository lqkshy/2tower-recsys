# Stage 1: the two-tower model picks 200 videos per user.
# Stage 2: a small ranking model re-orders them and keeps the best 50.
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

torch.manual_seed(0)
data = torch.load("prepared.pt")
train, test = data["train"], data["test"]
cats, n_users, n_items = data["categories"], data["n_users"], data["n_items"]
videos = data["test_videos"]

# Same split as train.py: the two-tower model never trained on these 5%
perm = torch.randperm(len(train))
held = train[perm[:int(0.05 * len(train))]].numpy()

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
model.load_state_dict(torch.load("model.pt"))
model.eval()
with torch.no_grad():
    U = model.users(torch.arange(n_users))
    V = model.items(torch.arange(n_items))

# ---- watch logs ----
folder = next(Path("data").rglob("big_matrix.csv")).parent
cols = ["user_id", "video_id", "play_duration", "video_duration"]
big = pd.read_csv(folder / "big_matrix.csv", usecols=cols)
small = pd.read_csv(folder / "small_matrix.csv", usecols=cols)

def key(u, v):
    return u * 100_000 + v

duration = np.zeros(n_items)
for df in (big, small):
    d = df.groupby("video_id").video_duration.median()
    duration[d.index.to_numpy()] = d.to_numpy() / 1000  # seconds

pairs = big.groupby(["user_id", "video_id"], as_index=False).agg(
    play=("play_duration", "sum"), dur=("video_duration", "first"))
pairs["liked"] = (pairs.play / pairs.dur >= 2.0).astype(int)
k = key(pairs.user_id, pairs.video_id)
pairs = pairs[~k.isin(key(small.user_id, small.video_id))]  # keep test pairs out
k = key(pairs.user_id, pairs.video_id)

# Ranker examples: held-out likes, plus 5% of watched-but-not-liked
rng = np.random.default_rng(0)
is_held = k.isin(key(held[:, 0], held[:, 1])).to_numpy()
is_neg = (pairs.liked.to_numpy() == 0) & (rng.random(len(pairs)) < 0.05)
examples = pairs[is_held | is_neg]
history = pairs[~(is_held | is_neg)]  # statistics come from other rows only

mean_like = history.liked.mean()

def like_stats(column, size):
    g = history.groupby(column).liked.agg(["sum", "count"])
    likes, watches = np.zeros(size), np.zeros(size)
    likes[g.index.to_numpy()] = g["sum"].to_numpy()
    watches[g.index.to_numpy()] = g["count"].to_numpy()
    return (likes + 20 * mean_like) / (watches + 20), np.log1p(watches)

video_rate, video_watches = like_stats("video_id", n_items)
user_rate, _ = like_stats("user_id", n_users)

def features(u, v):
    score = (U[torch.tensor(u)] * V[torch.tensor(v)]).sum(1).numpy()
    return np.column_stack(
        [score, duration[v], video_rate[v], video_watches[v], user_rate[u]])

ranker = HistGradientBoostingClassifier(
    max_iter=200, learning_rate=0.05, early_stopping=False, random_state=0)
ranker.fit(features(examples.user_id.to_numpy(), examples.video_id.to_numpy()),
           examples.liked.to_numpy())
print("Ranker trained on", len(examples), "examples")

# ---- test ----
test_users = test[:, 0].unique()
loved = torch.zeros(n_users, n_items, dtype=torch.bool)
loved[test[:, 0], test[:, 1]] = True
loved = loved[test_users][:, videos]

top200 = (U[test_users] @ V[videos].T).topk(200).indices  # positions in `videos`

u = test_users.repeat_interleave(200).numpy()
v = videos[top200.flatten()].numpy()
p = ranker.predict_proba(features(u, v))[:, 1]
p = torch.from_numpy(p).reshape(len(test_users), 200)

def measure(top, k=50):
    rel = loved.gather(1, top[:, :k]).float()
    n = loved.sum(1)
    disc = 1.0 / torch.log2(torch.arange(2, k + 2).float())
    ideal = disc.cumsum(0)[n.clamp(min=1, max=k) - 1]
    first = torch.where(rel.sum(1) > 0, 1.0 / (rel.argmax(1) + 1.0), 0.0)
    return (f"recall={(rel.sum(1) / n.clamp(min=1)).mean():.4f} "
            f"precision={rel.mean():.4f} "
            f"ndcg={((rel * disc).sum(1) / ideal).mean():.4f} "
            f"mrr={first.mean():.4f}")

def reorder(scores):
    return top200.gather(1, scores.argsort(1, descending=True))

short_first = -torch.from_numpy(duration[v]).reshape(len(test_users), 200)

found = loved.gather(1, top200).sum(1) / loved.sum(1).clamp(min=1)
print(f"Recall@200 of stage 1: {found.mean():.4f}")
print("Two-tower only  ->", measure(top200))
print("Shortest first  ->", measure(reorder(short_first)))
print("Re-ranked       ->", measure(reorder(p)))
