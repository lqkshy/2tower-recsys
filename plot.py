import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

data = torch.load("prepared.pt")
v = torch.load("vectors.pt")
cats = data["categories"][v["videos"]]

# 64 numbers per video -> 2 numbers
xy = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(v["items"].numpy())

# a video can have several categories; use the first one
main = cats.argmax(dim=1)
top = torch.bincount(main).topk(8).indices

plt.figure(figsize=(10, 8))
other = ~torch.isin(main, top)
plt.scatter(xy[other.numpy(), 0], xy[other.numpy(), 1], s=5, c="lightgrey", label="other")
for c in top.tolist():
    m = (main == c).numpy()
    plt.scatter(xy[m, 0], xy[m, 1], s=5, label=f"category {c}")
plt.legend(markerscale=3)
plt.title("Video vectors in 2D (t-SNE)")
plt.savefig("videos.png", dpi=150)
plt.show()