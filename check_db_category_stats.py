import sys
import io

# 修复Windows控制台编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pymysql
import pandas as pd

# 数据库连接配置
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'library_recommend',
    'charset': 'utf8mb4'
}

print("="*80)
print("数据库中的分类统计")
print("="*80)

try:
    # 连接数据库
    conn = pymysql.connect(**db_config)
    
    # 查询分类统计
    query = """
    SELECT 
        category1 AS category,
        COUNT(*) AS book_count
    FROM books
    WHERE category1 IS NOT NULL 
      AND category1 != ''
    GROUP BY category1
    ORDER BY book_count DESC
    """
    
    df = pd.read_sql(query, conn)
    
    # 计算总数
    total_books = df['book_count'].sum()
    
    print(f"\n总图书数: {total_books}")
    print(f"分类数量: {len(df)}")
    print(f"\n前20个分类（按图书数量排序）:")
    print("-"*80)
    
    db_total = 0
    for i, row in df.head(20).iterrows():
        db_total += row['book_count']
        print(f"{i+1:2d}. {row['category']:30s}: {row['book_count']:6d} 本图书")
    
    print("-"*80)
    print(f"前20个分类总计: {db_total} 本图书")
    print(f"占总图书比例: {db_total/total_books*100:.2f}%")
    
    # 检查是否有重复的book_id
    print("\n" + "="*80)
    print("检查重复图书ID")
    print("="*80)
    
    duplicate_query = """
    SELECT book_id, COUNT(*) as cnt
    FROM books
    GROUP BY book_id
    HAVING cnt > 1
    ORDER BY cnt DESC
    LIMIT 10
    """
    
    duplicates = pd.read_sql(duplicate_query, conn)
    if len(duplicates) > 0:
        print(f"发现 {len(duplicates)} 个重复的book_id:")
        print(duplicates.to_string(index=False))
    else:
        print("✅ 没有发现重复的book_id")
    
    conn.close()
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()