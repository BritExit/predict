import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 加载数据
df = pd.read_csv('data/predict/train.csv')
print(f"数据形状: {df.shape}")
print(f"特征列表: {df.columns.tolist()}")

# 基本信息
# print(df.info())
# print(df.describe(include='all'))

# 检查缺失值
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing,
    '缺失比例%': missing_percent
}).sort_values('缺失比例%', ascending=False)
print(missing_df)