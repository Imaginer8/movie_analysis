import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

# 页面设置
st.set_page_config(page_title="Movie Analysis Dashboard", layout="wide")

# 获取项目根目录（dashboard 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载数据（使用缓存加速）
@st.cache_data
def load_data():
    movies = pd.read_csv(os.path.join(BASE_DIR, "data/raw/movies.csv"))
    ratings = pd.read_csv(os.path.join(BASE_DIR, "data/raw/rating.csv"))
    users = pd.read_csv(os.path.join(BASE_DIR, "data/raw/user.csv"))
    tmdb_movies = pd.read_csv(os.path.join(BASE_DIR, "data/raw/tmdb_5000_movies.csv"))
    return movies, ratings, users, tmdb_movies

movies, ratings, users, tmdb_movies = load_data()

# 侧边栏导航
st.sidebar.title("导航")
page = st.sidebar.radio("选择页面", ["首页概览", "评分分析", "用户画像", "电影分析"])

if page == "首页概览":
    st.title("🎬 电影数据分析仪表盘")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("电影总数", movies.shape[0])
    col2.metric("用户总数", users.shape[0])
    col3.metric("评分总数", f"{ratings.shape[0]:,}")
    col4.metric("平均评分", f"{ratings['Rating'].mean():.2f}")
    
    st.subheader("数据集概览")
    st.write("本项目基于 MovieLens 1M 数据集和 TMDB 5000 电影数据集，"
             "进行用户行为分析和电影推荐系统构建。")

elif page == "评分分析":
    st.title("⭐ 评分分析")
    
    # 评分直方图
    fig, ax = plt.subplots()
    ax.hist(ratings['Rating'], bins=10, edgecolor='black')
    ax.set_xlabel('Rating')
    ax.set_ylabel('Count')
    ax.set_title('Rating Distribution')
    st.pyplot(fig)

elif page == "用户画像":
    st.title("👤 用户画像")
    
    # 性别分布
    st.subheader("性别分布")
    gender_counts = users['Gender'].value_counts()
    gender_labels = {1: "男性", 2: "女性"}
    gender_df = pd.DataFrame({
        '性别': [gender_labels.get(k, k) for k in gender_counts.index],
        '人数': gender_counts.values
    })
    fig1 = px.pie(gender_df, names='性别', values='人数', title='用户性别分布')
    st.plotly_chart(fig1, use_container_width=True)
    
    # 年龄分布
    st.subheader("年龄分布")
    age_bins = [0, 18, 25, 35, 45, 55, 100]
    age_labels = ['0-18', '18-25', '25-35', '35-45', '45-55', '55+']
    users['AgeGroup'] = pd.cut(users['Age'], bins=age_bins, labels=age_labels)
    age_counts = users['AgeGroup'].value_counts().sort_index()
    fig2 = px.bar(x=age_counts.index, y=age_counts.values,
                  labels={'x': '年龄段', 'y': '人数'},
                  title='用户年龄分布', color=age_counts.values,
                  color_continuous_scale='Blues')
    st.plotly_chart(fig2, use_container_width=True)
    
    # 职业分布
    st.subheader("职业分布")
    occ_counts = users['Occupation'].value_counts().head(10)
    fig3 = px.bar(x=occ_counts.values, y=occ_counts.index, orientation='h',
                  labels={'x': '人数', 'y': '职业编号'},
                  title='职业分布（Top 10）', color=occ_counts.values,
                  color_continuous_scale='Reds')
    st.plotly_chart(fig3, use_container_width=True, height=500)

elif page == "电影分析":
    st.title("🎥 电影分析")
    
    # 拆分电影类型（多类型用|分隔）
    all_genres = []
    for genres in movies['Genres'].dropna():
        all_genres.extend(genres.split('|'))
    genre_counts = pd.Series(all_genres).value_counts()
    
    # 电影类型分布
    st.subheader("电影类型分布")
    fig1 = px.bar(x=genre_counts.index, y=genre_counts.values,
                  labels={'x': '电影类型', 'y': '数量'},
                  title='各类型电影数量', color=genre_counts.values,
                  color_continuous_scale='Viridis')
    st.plotly_chart(fig1, use_container_width=True)
    
    # 评分最高电影排行榜
    st.subheader("评分最高电影排行榜")
    avg_ratings = ratings.groupby('MovieID')['Rating'].mean().reset_index()
    avg_ratings['Rating_Count'] = ratings.groupby('MovieID')['Rating'].count().values
    # 筛选评分次数>=100的电影
    popular_movies = avg_ratings[avg_ratings['Rating_Count'] >= 100].copy()
    popular_movies = popular_movies.sort_values('Rating', ascending=False).head(20)
    popular_movies = popular_movies.merge(movies[['MovieID', 'Title']], on='MovieID')
    
    fig2 = px.bar(popular_movies.head(10), x='Rating', y='Title', orientation='h',
                  labels={'Rating': '平均评分', 'Title': '电影名称'},
                  title='Top 10 高评分电影（评分次数≥100）',
                  color='Rating', color_continuous_scale='RdYlGn',
                  text='Rating')
    fig2.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    st.plotly_chart(fig2, use_container_width=True, height=500)
    
    # 热门电影排行榜（评分次数最多）
    st.subheader("热门电影排行榜")
    hot_movies = avg_ratings.sort_values('Rating_Count', ascending=False).head(20)
    hot_movies = hot_movies.merge(movies[['MovieID', 'Title']], on='MovieID')
    
    fig3 = px.bar(hot_movies.head(10), x='Rating_Count', y='Title', orientation='h',
                  labels={'Rating_Count': '评分次数', 'Title': '电影名称'},
                  title='Top 10 最受关注电影',
                  color='Rating_Count', color_continuous_scale='Blues',
                  text='Rating_Count')
    st.plotly_chart(fig3, use_container_width=True, height=500)
