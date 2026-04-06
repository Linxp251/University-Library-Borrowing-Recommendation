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
print("分类统计详细分析")
print("="*80)

try:
    conn = pymysql.connect(**db_config)
    
    # 1. 查询没有分类的图书
    no_category_query = """
    SELECT COUNT(*) AS cnt
    FROM books
    WHERE category1 IS NULL OR category1 = ''
    """
    
    df_no_cat = pd.read_sql(no_category_query, conn)
    no_category_count = df_no_cat['cnt'].iloc[0] if len(df_no_cat) > 0 else 0
    
    print(f"\n1. 没有分类的图书数量: {no_category_count}")
    
    # 2. 查询所有分类及其图书数量
    all_categories_query = """
    SELECT 
        category1 AS category,
        COUNT(*) AS book_count
    FROM books
    WHERE category1 IS NOT NULL 
      AND category1 != ''
    GROUP BY category1
    ORDER BY book_count DESC
    """
    
    df_categories = pd.read_sql(all_categories_query, conn)
    
    # 3. 计算统计数据
    total_with_category = df_categories['book_count'].sum()
    total_books = total_with_category + no_category_count
    
    print(f"\n2. 有分类的图书数量: {total_with_category}")
    print(f"3. 总图书数量: {total_books}")
    print(f"4. 分类数量: {len(df_categories)}")
    
    # 4. 前20个分类统计
    top_20 = df_categories.head(20)
    top_20_books = top_20['book_count'].sum()
    
    print(f"\n5. 前20个分类的图书数量: {top_20_books}")
    print(f"6. 剩余分类数量: {len(df_categories) - 20}")
    
    # 7. 剩余分类的图书数量
    remaining_categories = df_categories.iloc[20:]
    remaining_books = remaining_categories['book_count'].sum()
    
    print(f"7. 剩余分类的图书数量: {remaining_books}")
    
    # 8. 差异分析
    missing_books = total_books - top_20_books
    print(f"\n8. 前20个分类缺失的图书数量: {missing_books}")
    print(f"   - 没有分类的图书: {no_category_count}")
    print(f"   - 剩余分类的图书: {remaining_books}")
    
    # 9. 显示剩余分类
    if len(remaining_categories) > 0:
        print(f"\n剩余分类（共{len(remaining_categories)}个）:")
        print("-"*80)
        for i, row in remaining_categories.iterrows():
            print(f"{i+1:2d}. {row['category']:30s}: {row['book_count']:6d} 本图书")
    
    print("\n" + "="*80)
    print("总结:")
    print("="*80)
    print(f"总图书数: {total_books}")
    print(f"前20个分类显示的图书数: {top_20_books}")
    print(f"未显示的图书数: {missing_books}")
    print(f"未显示比例: {missing_books/total_books*100:.2f}%")
    
    conn.close()
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()