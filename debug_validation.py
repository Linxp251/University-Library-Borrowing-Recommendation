# 调试验证集构建
import pandas as pd
import pickle

# 加载数据
with open('processed_data/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

# 加载协同特征
with open('processed_data/collaborative_features.pkl', 'rb') as f:
    collab = pickle.load(f)

# 合并到encoders
encoders['dept_similarity'] = collab.get('dept_similarity', {})
encoders['dept_book_pop'] = collab.get('dept_book_pop', {})
encoders['cf_scores'] = collab.get('cf_scores', {})

print('=== 协同特征结构检查 ===')
print(f"dept_similarity 类型: {type(encoders['dept_similarity'])}")
print(f"dept_similarity 长度: {len(encoders['dept_similarity'])}")

# 检查几个示例
items = list(encoders['dept_similarity'].items())[:5]
print('\ndept_similarity 示例:')
for k, v in items:
    print(f'  键: {k} (类型: {type(k)}), 值: {v} (类型: {type(v)})')

print(f"\ndept_book_pop 长度: {len(encoders['dept_book_pop'])}")
items = list(encoders['dept_book_pop'].items())[:5]
print('dept_book_pop 示例:')
for k, v in items:
    print(f'  键: {k} (类型: {type(k)}), 值: {v} (类型: {type(v)})')

print(f"\ncf_scores 长度: {len(encoders['cf_scores'])}")
items = list(encoders['cf_scores'].items())[:5]
print('cf_scores 示例:')
for k, v in items:
    print(f'  键: {k} (类型: {type(k)}), 值: {v} (类型: {type(v)})')

# 测试查询
test_user_id = list(encoders['user_borrow_count'].keys())[0]
test_dept = '计算机学院'  # 假设
test_book_id = list(encoders['book_borrow_count'].keys())[0]

print(f'\n=== 测试查询 ===')
print(f'测试用户ID: {test_user_id}')
print(f'测试专业: {test_dept}')
print(f'测试图书ID: {test_book_id}')

# 测试dept_similarity查询
key = (test_user_id, test_dept)
result = encoders['dept_similarity'].get(key, 0.0)
print(f'\ndept_similarity[{key}] = {result} (类型: {type(result)})')

# 测试dept_book_pop查询
key = (test_dept, test_book_id)
result = encoders['dept_book_pop'].get(key, 0.0)
print(f'dept_book_pop[{key}] = {result} (类型: {type(result)})')

# 测试cf_scores查询
result = encoders['cf_scores'].get(test_book_id, 0.0)
print(f'cf_scores[{test_book_id}] = {result} (类型: {type(result)})')
