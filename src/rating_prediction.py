import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor
import os
import warnings
warnings.filterwarnings('ignore')

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载数据
print("=" * 50)
print("🎬 TMDB 电影评分预测模型")
print("=" * 50)

tmdb = pd.read_csv(os.path.join(BASE_DIR, "data/raw/tmdb_5000_movies.csv"))
print(f"原始数据大小: {tmdb.shape}")

# 选择特征列
feature_cols = ['budget', 'popularity', 'revenue', 'runtime', 'vote_count', 'vote_average']
df = tmdb[feature_cols].copy()

# 处理缺失值
print("\n处理缺失值...")
print(f"处理前缺失值: \n{df.isnull().sum()}")
df = df.dropna()
print(f"处理后数据大小: {df.shape}")

# 去重
df = df.drop_duplicates()
print(f"去重后数据大小: {df.shape}")

# 特征工程：创建新特征
print("\n创建新特征...")
df['revenue_per_budget'] = df['revenue'] / (df['budget'] + 1)  # 投入产出比
df['popularity_per_vote'] = df['popularity'] / (df['vote_count'] + 1)  # 单位评分的受欢迎度
df['budget_to_revenue'] = df['budget'] / (df['revenue'] + 1)  # 成本收入比
print(f"特征工程后列数: {df.shape[1]}")

# 定义特征和目标
target_col = 'vote_average'
feature_cols_extended = [c for c in df.columns if c != target_col]

X = df[feature_cols_extended]
y = df[target_col]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ========== 模型训练与评估 ==========
print("\n" + "=" * 50)
print("🤖 模型训练与评估")
print("=" * 50)

models = {
    '线性回归': LinearRegression(),
    '决策树': DecisionTreeRegressor(max_depth=10, random_state=42),
    '随机森林': RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
}

results = []

for name, model in models.items():
    print(f"\n训练 {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        '模型': name,
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'R²': round(r2, 4)
    })
    
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")

# 结果对比
print("\n" + "=" * 50)
print("📊 模型性能对比")
print("=" * 50)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# 找出最好的模型（按RMSE排序）
best_model_name = results_df.sort_values('RMSE').iloc[0]['模型']
best_model = [m for n, m in models.items() if n == best_model_name][0]
print(f"\n🏆 最佳模型: {best_model_name}")

# ========== 特征重要性分析 ==========
if best_model_name == '随机森林':
    print("\n" + "=" * 50)
    print("🔍 特征重要性分析（随机森林）")
    print("=" * 50)
    feature_importance = pd.DataFrame({
        '特征': feature_cols_extended,
        '重要性': best_model.feature_importances_
    }).sort_values('重要性', ascending=False)
    print(feature_importance.to_string(index=False))

# ========== 预测实例 ==========
print("\n" + "=" * 50)
print("🎯 预测实例（测试集前5条）")
print("=" * 50)
y_pred_best = best_model.predict(X_test_scaled)
example_df = pd.DataFrame({
    '真实评分': y_test.values[:5].round(2),
    '预测评分': y_pred_best[:5].round(2),
    '误差': (y_test.values[:5] - y_pred_best[:5]).round(2)
})
print(example_df.to_string(index=False))

print("\n✅ 评分预测模型构建完成！")