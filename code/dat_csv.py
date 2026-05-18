import pandas as pd

df = pd.read_csv(r'D:\workspace\VScode\data_analysis\movie_analysis\data\raw\users.dat', sep='::', engine='python', header=None,encoding='latin-1')
# 通常需要自己加表头
df.columns = ['UserID', 'Gender', 'Age','Occupation','Zip-code']
df.to_csv(r'D:\workspace\VScode\data_analysis\movie_analysis\data\raw\user.csv', index=False)