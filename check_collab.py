import pickle

with open('processed_data/collaborative_features.pkl', 'rb') as f:
    collab = pickle.load(f)

print('=== 协同特征结构检查 ===')
print()

# dept_similarity
if 'dept_similarity' in collab:
    ds = collab['dept_similarity']
    print(f'dept_similarity 类型: {type(ds)}')
    print(f'dept_similarity 长度: {len(ds)}')
    if ds:
        items = list(ds.items())[:3]
        for k, v in items:
            print(f'  示例: {k} -> {v} (类型: {type(v)})')
print()

# dept_book_pop
if 'dept_book_pop' in collab:
    dbp = collab['dept_book_pop']
    print(f'dept_book_pop 类型: {type(dbp)}')
    print(f'dept_book_pop 长度: {len(dbp)}')
    if dbp:
        items = list(dbp.items())[:3]
        for k, v in items:
            print(f'  示例: {k} -> {v} (类型: {type(v)})')
print()

# cf_scores
if 'cf_scores' in collab:
    cf = collab['cf_scores']
    print(f'cf_scores 类型: {type(cf)}')
    print(f'cf_scores 长度: {len(cf)}')
    if cf:
        items = list(cf.items())[:3]
        for k, v in items:
            print(f'  示例: {k} -> {v} (类型: {type(v)})')
