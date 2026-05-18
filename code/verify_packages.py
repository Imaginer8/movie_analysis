import sys

pkgs = {
    'pandas': 'pandas',
    'numpy': 'numpy',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'plotly': 'plotly',
    'sklearn': 'sklearn',
    'statsmodels': 'statsmodels',
    'scipy': 'scipy',
    'wordcloud': 'wordcloud',
    'mysql.connector': 'mysql.connector',
    'pymongo': 'pymongo',
    'redis': 'redis',
    'fastapi': 'fastapi',
    'uvicorn': 'uvicorn',
    'streamlit': 'streamlit',
    'pyecharts': 'pyecharts',
    'surprise': 'surprise',
    'transformers': 'transformers',
    'pyspark': 'pyspark',
}

print('='*60)
print('验证所有包安装结果')
print('='*60)
ok = True
for name, mod in pkgs.items():
    try:
        m = __import__(mod)
        v = getattr(m, '__version__', 'N/A')
        print(f'  [OK] {name} == {v}')
    except Exception as e:
        print(f'  [FAIL] {name}: {e}')
        ok = False
print('='*60)
print('全部验证通过!' if ok else '存在失败的包!')