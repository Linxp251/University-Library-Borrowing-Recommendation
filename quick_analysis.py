import pandas as pd
df = pd.read_csv('submission.csv')
book_counts = df['book_id'].value_counts()

# 输出到文件
with open('submission_analysis_result.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("Submission.csv 推荐数据分析\n")
    f.write("=" * 60 + "\n\n")
    
    f.write(f"📊 基本统计:\n")
    f.write(f"  总推荐数: {len(df)} 条\n")
    f.write(f"  用户数: {df['user_id'].nunique()} 个\n")
    f.write(f"  不同图书数: {df['book_id'].nunique()} 本\n\n")
    
    f.write(f"📚 图书推荐频次分析:\n")
    f.write(f"  最多被推荐的书: book_id={book_counts.index[0]}, 推荐了 {book_counts.iloc[0]} 次\n")
    f.write(f"  最少被推荐的书: 推荐了 {book_counts.iloc[-1]} 次\n")
    f.write(f"  平均每本书被推荐: {book_counts.mean():.2f} 次\n\n")
    
    f.write(f"📈 推荐次数分布:\n")
    freq_distribution = book_counts.value_counts().sort_index()
    for freq, count in freq_distribution.items():
        f.write(f"  推荐{freq}次的图书: {count} 本\n")
    
    f.write(f"\n🔥 Top 20 最热门推荐图书:\n")
    for i, (book_id, count) in enumerate(book_counts.head(20).items(), 1):
        f.write(f"  {i:2d}. book_id={book_id:5d}, 推荐了 {count:3d} 次\n")
    
    unique_books = book_counts[book_counts == 1]
    f.write(f"\n💎 仅推荐1次的图书（独特推荐）:\n")
    f.write(f"  数量: {len(unique_books)} 本\n")
    if len(unique_books) > 0:
        f.write(f"  占比: {len(unique_books) / len(book_counts) * 100:.1f}%\n")
    
    f.write(f"\n📊 推荐集中度:\n")
    top_10_count = book_counts.head(10).sum()
    top_50_count = book_counts.head(50).sum()
    top_100_count = book_counts.head(100).sum()
    f.write(f"  Top 10 图书占总推荐: {top_10_count / len(df) * 100:.1f}%\n")
    f.write(f"  Top 50 图书占总推荐: {top_50_count / len(df) * 100:.1f}%\n")
    f.write(f"  Top 100 图书占总推荐: {top_100_count / len(df) * 100:.1f}%\n")

print("分析完成，结果已保存到 submission_analysis_result.txt")
