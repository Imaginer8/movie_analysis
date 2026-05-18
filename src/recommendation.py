import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split as surprise_split
from surprise import accuracy

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载数据
movies = pd.read_csv(os.path.join(BASE_DIR, "data/raw/movies.csv"))
ratings = pd.read_csv(os.path.join(BASE_DIR, "data/raw/rating.csv"))

print("=" * 50)
print("📊 数据基本信息")
print("=" * 50)
print(f"电影数: {movies.shape[0]}")
print(f"评分记录数: {ratings.shape[0]}")
print(f"用户数: {ratings['UserID'].nunique()}")
print(f"电影数(评分中): {ratings['MovieID'].nunique()}")

# 创建用户-物品矩阵
print("\n" + "=" * 50)
print("🔄 构建用户-物品评分矩阵")
print("=" * 50)
user_movie_matrix = ratings.pivot_table(
    index='UserID', 
    columns='MovieID', 
    values='Rating'
).fillna(0)

print(f"矩阵形状: {user_movie_matrix.shape}")

# 计算电影之间的相似度（基于用户评分）
print("\n" + "=" * 50)
print("🔗 计算电影相似度矩阵")
print("=" * 50)
movie_similarity = cosine_similarity(user_movie_matrix.T)
movie_similarity_df = pd.DataFrame(
    movie_similarity,
    index=user_movie_matrix.columns,
    columns=user_movie_matrix.columns
)
print(f"相似度矩阵形状: {movie_similarity_df.shape}")

# 定义推荐函数
def recommend_movies_by_movie(movie_id, top_n=10):
    """基于物品的协同过滤：找与某部电影最相似的电影"""
    if movie_id not in movie_similarity_df.index:
        return f"MovieID {movie_id} 不在数据中"
    
    sim_scores = movie_similarity_df[movie_id].sort_values(ascending=False)
    # 排除自身（相似度为1）
    sim_scores = sim_scores.iloc[1:top_n+1]
    
    result = movies[movies['MovieID'].isin(sim_scores.index)][['MovieID', 'Title']].copy()
    result['Similarity'] = sim_scores.values
    return result

def recommend_movies_for_user(user_id, top_n=10):
    """为用户推荐电影：根据用户历史评分推荐"""
    # 获取用户已评分的电影
    user_rated = ratings[ratings['UserID'] == user_id]
    
    if user_rated.empty:
        return f"UserID {user_id} 没有评分记录"
    
    # 找用户评分最高的电影（>=4分）
    high_rated = user_rated[user_rated['Rating'] >= 4]['MovieID'].values
    
    if len(high_rated) == 0:
        # 如果没高分电影，用评分最高的电影
        high_rated = user_rated.sort_values('Rating', ascending=False).head(3)['MovieID'].values
    
    print(f"用户 {user_id} 喜欢 {len(high_rated)} 部电影")
    
    # 根据这些高评分电影推荐相似的电影
    recommendations = []
    for movie_id in high_rated[:3]:  # 取前3部
        sim_movies = recommend_movies_by_movie(movie_id, top_n=5)
        if isinstance(sim_movies, pd.DataFrame):
            recommendations.append(sim_movies)
    
    if not recommendations:
        return "无法生成推荐"
    
    all_recs = pd.concat(recommendations)
    # 去重并按相似度排序
    all_recs = all_recs.drop_duplicates('MovieID')
    all_recs = all_recs.sort_values('Similarity', ascending=False).head(top_n)
    
    return all_recs

# 测试推荐效果
print("\n" + "=" * 50)
print("🎯 测试推荐结果")
print("=" * 50)

# 找与 Toy Story (MovieID=1) 相似的电影
print("\n📌 与 Toy Story 最相似的电影:")
try:
    toy_story_similar = recommend_movies_by_movie(1, top_n=5)
    print(toy_story_similar[['Title', 'Similarity']].to_string(index=False))
except Exception as e:
    print(f"错误: {e}")

# 找与 Jurassic Park (MovieID=2) 相似的电影
print("\n📌 与 Jurassic Park 最相似的电影:")
try:
    jurassic_similar = recommend_movies_by_movie(2, top_n=5)
    print(jurassic_similar[['Title', 'Similarity']].to_string(index=False))
except Exception as e:
    print(f"错误: {e}")

# ========== SVD 矩阵分解推荐 ==========
print("\n" + "=" * 50)
print("🧠 SVD 矩阵分解推荐")
print("=" * 50)

# 准备 Surprise 格式数据
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['UserID', 'MovieID', 'Rating']], reader)

# 划分训练集和测试集
trainset, testset = surprise_split(data, test_size=0.2, random_state=42)
print(f"训练集大小: {trainset.n_ratings}")
print(f"测试集大小: {len(testset)}")

# 训练 SVD 模型
print("\n训练 SVD 模型中...")
svd = SVD(n_factors=100, random_state=42)
svd.fit(trainset)

# 评估
predictions = svd.test(testset)
rmse = accuracy.rmse(predictions)
mae = accuracy.mae(predictions)

print(f"\n📊 SVD 模型评估结果:")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAE:  {mae:.4f}")

# 为用户推荐
def svd_recommend(user_id, top_n=10):
    """使用 SVD 为用户推荐电影"""
    # 获取用户未评分过的电影
    user_rated = ratings[ratings['UserID'] == user_id]['MovieID'].values
    all_movies = ratings['MovieID'].unique()
    unrated_movies = [m for m in all_movies if m not in user_rated]
    
    # 预测评分
    predictions = []
    for movie_id in unrated_movies[:500]:  # 取前500部未评分电影
        pred = svd.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))
    
    # 按预测评分排序
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_movies = predictions[:top_n]
    
    result = movies[movies['MovieID'].isin([m[0] for m in top_movies])][['MovieID', 'Title']].copy()
    pred_dict = dict(top_movies)
    result['Predicted_Rating'] = result['MovieID'].map(pred_dict)
    return result

# 测试 SVD 推荐
print("\n📌 SVD 为用户 UserID=1 推荐电影:")
try:
    svd_recs = svd_recommend(1, top_n=10)
    print(svd_recs[['Title', 'Predicted_Rating']].to_string(index=False))
except Exception as e:
    print(f"错误: {e}")