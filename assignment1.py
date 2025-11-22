#!/usr/bin/env python3
import gzip
import json
import random
import math
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


MF_FACTORS = 50
MF_LR = 0.005
MF_REG = 0.02
MF_EPOCHS = 25


MF_HOLDOUT = 15000

TRAIN_POS_CAP = 50000
VAL_POS_CAP = 10000
POPULARITY_ENSEMBLE = False   


TFIDF_MAX_FEATURES = 8000
CATEGORY_C = 1.0
CATEGORY_MAX_ITER = 1000


RIDGE_ALPHAS = np.logspace(-3, 1, 9)   
BLEND_STEPS = 101                      


THRESH_PENALTY = 0.02  

def load_interactions(path="train_Interactions.csv.gz"):
    print("Loading interactions...", path)
    return pd.read_csv(path)

def load_json_gz(path):
    data = []
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                obj = eval(line)
            data.append(obj)
    return data


inter_df = load_interactions("train_Interactions.csv.gz")
print(f"Interactions: {len(inter_df)}")

users_list = inter_df['userID'].astype(str).tolist()
items_list = inter_df['bookID'].astype(str).tolist()
ratings_list = inter_df['rating'].astype(float).tolist()


book_pop_full = Counter(items_list)


user_ratings_full = defaultdict(list)
book_ratings_full = defaultdict(list)
for u, b, r in zip(users_list, items_list, ratings_list):
    user_ratings_full[u].append(r)
    book_ratings_full[b].append(r)


all_books = list({b for b in items_list})
all_users = list({u for u in users_list})


print("\n" + "="*60)
print("TASK: Rating prediction (MF + stacking)")
print("="*60)

n_inter = len(ratings_list)
idxs = np.arange(n_inter)
rng = np.random.RandomState(SEED)


hold_size = min(MF_HOLDOUT, max(1, n_inter // 10))
holdout_idxs = set(rng.choice(n_inter, size=hold_size, replace=False))
train_idxs = [i for i in idxs if i not in holdout_idxs]
holdout_idxs = sorted(list(holdout_idxs))

print(f"MF train interactions: {len(train_idxs)}, MF holdout: {len(holdout_idxs)}")


train_users = [users_list[i] for i in train_idxs]
train_items = [items_list[i] for i in train_idxs]
train_ratings = [ratings_list[i] for i in train_idxs]


unique_users = list({u for u in train_users})
unique_items = list({b for b in train_items})
user_index = {u: i for i, u in enumerate(unique_users)}
item_index = {b: i for i, b in enumerate(unique_items)}
n_users = len(unique_users)
n_items = len(unique_items)
print(f"MF: n_users={n_users}, n_items={n_items}")


r_u = np.array([user_index[u] for u in train_users], dtype=np.int32)
r_i = np.array([item_index[b] for b in train_items], dtype=np.int32)
r_vals = np.array(train_ratings, dtype=np.float32)


mu = np.mean(r_vals)
bu = np.zeros(n_users, dtype=np.float32)
bi = np.zeros(n_items, dtype=np.float32)
P = 0.1 * np.random.randn(n_users, MF_FACTORS).astype(np.float32)
Q = 0.1 * np.random.randn(n_items, MF_FACTORS).astype(np.float32)

print(f"Global mean (train split): {mu:.4f}")
print(f"Training MF: factors={MF_FACTORS}, lr={MF_LR}, reg={MF_REG}, epochs={MF_EPOCHS}")


for epoch in range(1, MF_EPOCHS + 1):
    perm = np.arange(len(r_vals))
    np.random.shuffle(perm)
    sq_err = 0.0
    for t in perm:
        u = r_u[t]
        i = r_i[t]
        r = r_vals[t]
        pred = mu + bu[u] + bi[i] + P[u].dot(Q[i])
        err = r - pred
        sq_err += err * err
        bu[u] += MF_LR * (err - MF_REG * bu[u])
        bi[i] += MF_LR * (err - MF_REG * bi[i])
        Pu = P[u].copy()
        P[u] += MF_LR * (err * Q[i] - MF_REG * P[u])
        Q[i] += MF_LR * (err * Pu - MF_REG * Q[i])
    train_mse = sq_err / len(r_vals)
    print(f"Epoch {epoch}/{MF_EPOCHS} Train MSE: {train_mse:.6f}")


K_smooth = 5.0
user_ratings_train = defaultdict(list)
book_ratings_train = defaultdict(list)
for u, b, r in zip(train_users, train_items, train_ratings):
    user_ratings_train[u].append(r)
    book_ratings_train[b].append(r)
user_reg_mean = {}
book_reg_mean = {}
for u, vals in user_ratings_train.items():
    user_reg_mean[u] = (sum(vals) + K_smooth * mu) / (len(vals) + K_smooth)
for b, vals in book_ratings_train.items():
    book_reg_mean[b] = (sum(vals) + K_smooth * mu) / (len(vals) + K_smooth)

def mf_predict(u_str, b_str):
    if (u_str in user_index) and (b_str in item_index):
        u = user_index[u_str]
        i = item_index[b_str]
        return float(mu + bu[u] + bi[i] + P[u].dot(Q[i]))
    return None

hold_users = [users_list[i] for i in holdout_idxs]
hold_items = [items_list[i] for i in holdout_idxs]
hold_ratings = [ratings_list[i] for i in holdout_idxs]

hold_features = []
hold_targets = []
for u, b, r in zip(hold_users, hold_items, hold_ratings):
    mf_p = mf_predict(u, b)
    has_mf = 1 if mf_p is not None else 0
    mf_val = mf_p if mf_p is not None else mu
    u_mean = user_reg_mean.get(u, mu)
    b_mean = book_reg_mean.get(b, mu)
    user_count = len(user_ratings_train.get(u, []))
    book_pop = len(book_ratings_train.get(b, []))

    dot = 0.0; unorm = 0.0; inorm = 0.0
    if (u in user_index) and (b in item_index):
        ui = user_index[u]; bi_i = item_index[b]
        dot = float(P[ui].dot(Q[bi_i]))
        unorm = float(np.linalg.norm(P[ui]))
        inorm = float(np.linalg.norm(Q[bi_i]))
    hold_features.append([mf_val, has_mf, u_mean, b_mean, user_count, book_pop, dot, unorm, inorm])
    hold_targets.append(r)

hold_X = np.array(hold_features, dtype=np.float32)
hold_y = np.array(hold_targets, dtype=np.float32)
print(f"Stacking holdout features: {hold_X.shape}")

baselines = 0.5 * (hold_X[:, 2] + hold_X[:, 3])

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

best = (None, None, 1e9)
for a in RIDGE_ALPHAS:
    r = Ridge(alpha=float(a), random_state=SEED).fit(hold_X, hold_y)
    ridge_pred = r.predict(hold_X)
    for w in np.linspace(0.0, 1.0, BLEND_STEPS):
        pred = w * ridge_pred + (1.0 - w) * baselines
        mse = mean_squared_error(hold_y, pred)
        if mse < best[2]:
            best = (float(a), float(w), float(mse))

best_alpha, best_blend, best_mse = best
print("Best stacking grid result (alpha, blend, mse):", best_alpha, best_blend, best_mse)

final_ridge = Ridge(alpha=best_alpha, random_state=SEED).fit(hold_X, hold_y)
print("Final Ridge trained on holdout.")

def predict_rating_final(u_str, b_str):
    mf_p = mf_predict(u_str, b_str)
    mf_val = mf_p if mf_p is not None else mu
    u_mean = user_reg_mean.get(u_str, mu)
    b_mean = book_reg_mean.get(b_str, mu)
    user_count = len(user_ratings_train.get(u_str, []))
    book_pop = len(book_ratings_train.get(b_str, []))

    dot = 0.0; unorm = 0.0; inorm = 0.0
    if (u_str in user_index) and (b_str in item_index):
        ui = user_index[u_str]; bi_i = item_index[b_str]
        dot = float(P[ui].dot(Q[bi_i]))
        unorm = float(np.linalg.norm(P[ui]))
        inorm = float(np.linalg.norm(Q[bi_i]))
    feats = np.array([[mf_val, 1 if mf_p is not None else 0, u_mean, b_mean, user_count, book_pop, dot, unorm, inorm]], dtype=np.float32)
    ridge_pred = float(final_ridge.predict(feats)[0])
    baseline = 0.5 * (u_mean + b_mean)
    pred = best_blend * ridge_pred + (1.0 - best_blend) * baseline
    return float(min(5.0, max(1.0, pred)))

print("Writing predictions_Rating.csv ...")
with open("pairs_Rating.csv", "r", encoding="utf8") as pfile, open("predictions_Rating.csv", "w", encoding="utf8") as out:
    out.write(pfile.readline())
    for line in pfile:
        line = line.strip()
        if not line:
            continue
        u, b = line.split(",")
        pred = predict_rating_final(u, b)
        out.write(f"{u},{b},{pred:.4f}\n")
print("Done ratings.")

print("\n" + "="*60)
print("TASK: Read prediction (history-based classifier - HGB)")
print("="*60)

user_inter_list = defaultdict(list)
for u, b in zip(users_list, items_list):
    user_inter_list[u].append(b)

hist_user_books = defaultdict(set)
hist_book_users = defaultdict(set)
heldout_pairs = []

for u, books in user_inter_list.items():
    if len(books) <= 1:
        for b in books:
            hist_user_books[u].add(b)
            hist_book_users[b].add(u)
        continue
    rnd = np.random.RandomState(seed=(SEED + (hash(u) & 0xffffffff) % 100000))
    perm = rnd.permutation(len(books))
    k = max(1, int(math.ceil(0.2 * len(books))))
    k = min(k, len(books)//2) if len(books) > 2 else 1
    hold_idx = perm[:k]
    hist_idx = perm[k:]
    for i in hist_idx:
        b = books[i]
        hist_user_books[u].add(b)
        hist_book_users[b].add(u)
    for i in hold_idx:
        heldout_pairs.append((u, books[i]))

hist_max_pop = max((len(v) for v in hist_book_users.values()), default=1)
hist_user_max_count = max((len(v) for v in hist_user_books.values()), default=1)

def build_feat_from_history(u, b):
    pop = len(hist_book_users.get(b, set()))
    pop_norm = pop / hist_max_pop if hist_max_pop > 0 else 0.0
    user_cnt = len(hist_user_books.get(u, set()))
    user_norm = user_cnt / hist_user_max_count if hist_user_max_count > 0 else 0.0
    in_history = 1 if b in hist_user_books.get(u, set()) else 0
    b_readers = hist_book_users.get(b, set())
    max_j = 0.0
    for ob in hist_user_books.get(u, set()):
        ordr = hist_book_users.get(ob, set())
        if ordr:
            inter = len(b_readers & ordr)
            union = len(b_readers | ordr) if (b_readers | ordr) else 1
            sim = inter / union
            if sim > max_j:
                max_j = sim
    uavg = np.mean(user_ratings_full.get(u, [3.0]))
    bavg = np.mean(book_ratings_full.get(b, [3.0]))
    return [pop_norm, user_norm, in_history, max_j, (uavg - 1.0) / 4.0, (bavg - 1.0) / 4.0, 1 if pop >= 0.01 * hist_max_pop else 0]

from sklearn.model_selection import train_test_split
train_pos_for_clf, val_pos_for_clf = train_test_split(heldout_pairs, test_size=0.2, random_state=SEED)

rng2 = np.random.RandomState(SEED)
if len(train_pos_for_clf) > TRAIN_POS_CAP:
    train_pos_for_clf = [train_pos_for_clf[i] for i in rng2.choice(len(train_pos_for_clf), TRAIN_POS_CAP, replace=False)]
if len(val_pos_for_clf) > VAL_POS_CAP:
    val_pos_for_clf = [val_pos_for_clf[i] for i in rng2.choice(len(val_pos_for_clf), VAL_POS_CAP, replace=False)]

def sample_negatives_fast_for(pos_pairs, rng_seed=SEED, all_books_local=None):
    rng = np.random.RandomState(rng_seed)
    negs = []
    if all_books_local is None:
        all_books_list = all_books
    else:
        all_books_list = all_books_local
    for (u, _) in pos_pairs:
        sampled = False
        for _ in range(25):
            b = rng.choice(all_books_list)
            if b not in hist_user_books.get(u, set()):
                negs.append((u, b))
                sampled = True
                break
        if not sampled:
            candidates = list(set(all_books_list) - hist_user_books.get(u, set()))
            if candidates:
                negs.append((u, rng.choice(candidates)))
            else:
                negs.append((u, rng.choice(all_books_list)))
    return negs

train_negs = sample_negatives_fast_for(train_pos_for_clf, rng_seed=SEED)
val_negs = sample_negatives_fast_for(val_pos_for_clf, rng_seed=SEED+1)

train_X = []
train_y = []
for u, b in train_pos_for_clf:
    train_X.append(build_feat_from_history(u, b))
    train_y.append(1)
for u, b in train_negs[:len(train_pos_for_clf)]:
    train_X.append(build_feat_from_history(u, b))
    train_y.append(0)
train_X = np.array(train_X, dtype=np.float32)
train_y = np.array(train_y, dtype=np.int32)

val_X = []
val_y = []
for u, b in val_pos_for_clf:
    val_X.append(build_feat_from_history(u, b))
    val_y.append(1)
for u, b in val_negs[:len(val_pos_for_clf)]:
    val_X.append(build_feat_from_history(u, b))
    val_y.append(0)
val_X = np.array(val_X, dtype=np.float32)
val_y = np.array(val_y, dtype=np.int32)

from sklearn.ensemble import HistGradientBoostingClassifier
clf_read = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
clf_read.fit(train_X, train_y)

val_probs = clf_read.predict_proba(val_X)[:, 1]
best_thresh = 0.5
best_score = -1e9
best_acc = 0.0
best_pos_rate = 0.0
for thr in np.linspace(0.0, 1.0, 501):
    preds = (val_probs >= thr).astype(int)
    acc = (preds == val_y).mean()
    pos_rate = preds.mean()
    score = acc - THRESH_PENALTY * abs(pos_rate - 0.5)
    if score > best_score:
        best_score = score
        best_thresh = float(thr)
        best_acc = acc
        best_pos_rate = pos_rate

print("Read train acc (HGB):", clf_read.score(train_X, train_y))
print("Best validation acc (penalized):", best_acc, "pos_rate:", best_pos_rate, "threshold:", best_thresh)

top_pop_set = set()
if POPULARITY_ENSEMBLE:
    total_reads = sum(book_pop_full.values())
    cum = 0
    for b, cnt in book_pop_full.most_common():
        cum += cnt
        top_pop_set.add(b)
        if (cum / total_reads) >= POPULARITY_FRACTION:
            break
    print(f"Popularity ensemble enabled: {len(top_pop_set)} books (~{POPULARITY_FRACTION*100:.1f}% reads)")

print("Writing predictions_Read.csv ...")
with open("pairs_Read.csv", "r", encoding="utf8") as pfile, open("predictions_Read.csv", "w", encoding="utf8") as out:
    out.write(pfile.readline())
    count = 0
    pos = 0
    for line in pfile:
        line = line.strip()
        if not line:
            continue
        u, b = line.split(",")
        feats = np.array(build_feat_from_history(u, b), dtype=np.float32).reshape(1, -1)
        prob = float(clf_read.predict_proba(feats)[0, 1])
        pred = int(prob >= best_thresh)
    
        if POPULARITY_ENSEMBLE and b in top_pop_set:
            pred = 1
        out.write(f"{u},{b},{pred}\n")
        count += 1
        pos += pred
print(f"Wrote {count} read preds, positives: {pos}")

print("\n" + "="*60)
print("TASK: Category prediction (TF-IDF + LogisticRegression)")
print("="*60)

train_cat = load_json_gz("train_Category.json.gz")
test_cat = load_json_gz("test_Category.json.gz")
print(f"Category train/test sizes: {len(train_cat)}/{len(test_cat)}")

def safe_text(obj):
    return (obj.get("review_text") or "").lower()

train_texts = [safe_text(d) for d in train_cat]
test_texts = [safe_text(d) for d in test_cat]

tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, stop_words='english', ngram_range=(1,2), min_df=2, max_df=0.95)
X_text_train = tfidf.fit_transform(train_texts)
X_text_test = tfidf.transform(test_texts)

def meta_features(d):
    text = d.get("review_text", "") or ""
    length = len(text.split())
    rating = float(d.get("rating", 3.0) or 3.0)
    n_votes = int(d.get("n_votes", 0) or 0)
    return [rating, n_votes, length]

X_meta_train = np.array([meta_features(d) for d in train_cat], dtype=np.float32)
X_meta_test = np.array([meta_features(d) for d in test_cat], dtype=np.float32)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler(with_mean=False)
X_meta_train_s = sc.fit_transform(X_meta_train)
X_meta_test_s = sc.transform(X_meta_test)

from scipy.sparse import hstack, csr_matrix
X_train_cat = hstack([X_text_train, csr_matrix(X_meta_train_s)])
X_test_cat = hstack([X_text_test, csr_matrix(X_meta_test_s)])
y_train_cat = np.array([int(d['genreID']) for d in train_cat], dtype=np.int32)

from sklearn.linear_model import LogisticRegression
print("Training LogisticRegression(saga) on TF-IDF + meta features...")
clf_cat = LogisticRegression(solver='saga', multi_class='multinomial', C=CATEGORY_C, max_iter=CATEGORY_MAX_ITER, n_jobs=-1)
clf_cat.fit(X_train_cat, y_train_cat)

y_pred_cat = clf_cat.predict(X_test_cat)

with open("predictions_Category.csv", "w", encoding="utf8") as out:
    out.write("userID,reviewID,prediction\n")
    for i, d in enumerate(test_cat):
        out.write(f"{d.get('user_id')},{d.get('review_id')},{int(y_pred_cat[i])}\n")

print("\nAll prediction files created:")
print(" - predictions_Rating.csv")
print(" - predictions_Read.csv")
print(" - predictions_Category.csv")
print("\nDone.")