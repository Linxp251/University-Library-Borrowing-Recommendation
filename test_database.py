"""
测试数据库连接和推荐系统
"""
import sys
import io

# 修复Windows控制台编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from database.db_manager import DatabaseManager, get_db_manager

def test_database_connection():
    """测试数据库连接"""
    print("="*60)
    print("测试1：数据库连接")
    print("="*60)
    
    try:
        db = get_db_manager()
        stats = db.get_database_stats()
        
        print("\n✅ 数据库连接成功！")
        print("\n📊 数据统计：")
        print(f"   图书总数: {stats['total_books']:,}")
        print(f"   用户总数: {stats['total_users']:,}")
        print(f"   借阅记录: {stats['total_interactions']:,}")
        print(f"   用户兴趣: {stats['total_interests']:,}")
        return True
        
    except Exception as e:
        print(f"\n❌ 数据库连接失败: {e}")
        return False

def test_data_loading():
    """测试数据加载"""
    print("\n" + "="*60)
    print("测试2：数据加载")
    print("="*60)
    
    try:
        db = get_db_manager()
        
        # 测试加载图书
        print("\n📚 加载图书数据...")
        books = db.get_all_books()
        print(f"   ✅ 成功加载 {len(books)} 本图书")
        print(f"   示例: {books.iloc[0]['title']}")
        
        # 测试加载用户
        print("\n👥 加载用户数据...")
        users = db.get_all_users()
        print(f"   ✅ 成功加载 {len(users)} 个用户")
        
        # 测试加载借阅记录
        print("\n📖 加载借阅记录...")
        interactions = db.get_all_interactions()
        print(f"   ✅ 成功加载 {len(interactions)} 条记录")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_user_queries():
    """测试用户查询"""
    print("\n" + "="*60)
    print("测试3：用户查询")
    print("="*60)
    
    try:
        db = get_db_manager()
        
        # 测试用户历史
        user_id = 1
        print(f"\n🔍 查询用户 {user_id} 的借阅历史...")
        history = db.get_user_interactions(user_id)
        print(f"   ✅ 找到 {len(history)} 条借阅记录")
        if len(history) > 0:
            print(f"   最近借阅: {history.iloc[0]['title']}")
        
        # 测试用户兴趣
        print(f"\n🔍 查询用户 {user_id} 的兴趣...")
        interests = db.get_user_interests(user_id)
        print(f"   ✅ 找到 {len(interests)} 条兴趣记录")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 用户查询失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_recommender():
    """测试推荐系统"""
    print("\n" + "="*60)
    print("测试4：混合推荐系统")
    print("="*60)
    
    try:
        from hybrid_recommender import HybridRecommender
        
        print("\n🔧 初始化推荐器（使用数据库）...")
        recommender = HybridRecommender(use_database=True)
        
        # 测试老用户推荐
        user_id = 1
        print(f"\n🔥 测试用户 {user_id} 的推荐...")
        user_type = recommender.detect_user_type(user_id)
        print(f"   用户类型: {user_type}")
        
        recommendations = recommender.recommend(user_id, n=10)
        print(f"   ✅ 生成 {len(recommendations)} 条推荐")
        
        if recommendations:
            print("\n   📖 推荐结果（前3本）:")
            # 检查recommendations是字典还是列表
            if isinstance(recommendations, dict) and 'recommendations' in recommendations:
                # 对于返回完整结果字典的情况
                rec_list = recommendations['recommendations']
                for i, rec in enumerate(rec_list[:3], 1):
                    print(f"      {i}. {rec['title']}")
                    print(f"         理由: {rec['reason']}")
                    print(f"         分数: {rec['score']:.3f}")
            else:
                # 对于直接返回列表的情况
                for i, rec in enumerate(recommendations[:3], 1):
                    print(f"      {i}. {rec['title']}")
                    print(f"         理由: {rec['reason']}")
                    print(f"         分数: {rec['score']:.3f}")
        
        # 测试新用户推荐
        new_user_id = 999999
        print(f"\n⚡ 测试新用户 {new_user_id} 的推荐...")
        user_type = recommender.detect_user_type(new_user_id)
        print(f"   用户类型: {user_type}")
        
        recommendations = recommender.recommend(new_user_id, n=10)
        print(f"   ✅ 生成 {len(recommendations)} 条推荐")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 推荐系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_save_interests():
    """测试保存用户兴趣"""
    print("\n" + "="*60)
    print("测试5：保存用户兴趣")
    print("="*60)
    
    try:
        db = get_db_manager()
        
        # 测试用户
        test_user_id = 999
        
        # 准备测试数据
        test_interests = [
            {'type': 'category', 'value': '计算机科学', 'score': 5.0},
            {'type': 'category', 'value': '文学', 'score': 3.0},
            {'type': 'author', 'value': 'Ian Goodfellow', 'score': 4.0},
        ]
        
        print(f"\n💾 保存用户 {test_user_id} 的兴趣...")
        db.save_user_interests(test_user_id, test_interests)
        
        # 验证
        print(f"\n🔍 验证保存结果...")
        interests = db.get_user_interests(test_user_id)
        print(f"   ✅ 成功保存 {len(interests)} 条兴趣")
        
        if len(interests) > 0:
            print("\n   兴趣列表:")
            for _, interest in interests.iterrows():
                print(f"      - {interest['interest_type']}: {interest['interest_value']} (分数: {interest['score']})")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 保存兴趣失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("🧪 数据库集成测试套件")
    print("="*60)
    
    results = {}
    
    # 运行测试
    results['连接'] = test_database_connection()
    
    if results['连接']:
        results['加载'] = test_data_loading()
        results['查询'] = test_user_queries()
        results['推荐'] = test_recommender()
        results['兴趣'] = test_save_interests()
    else:
        print("\n⚠️ 数据库连接失败，跳过其他测试")
        return False
    
    # 总结
    print("\n" + "="*60)
    print("📊 测试结果总结")
    print("="*60)
    
    for test_name, result in results.items():
        status = "✅ 通过" if result else "❌ 失败"
        print(f"   {test_name}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 所有测试通过！数据库集成成功！")
    else:
        print("\n⚠️ 部分测试失败，请检查错误信息")
    
    return all_passed

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
