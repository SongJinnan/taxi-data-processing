#VendorID tpep_pickup_datetime tpep_dropoff_datetime  passenger_count
#trip_distance  RatecodeID store_and_fwd_flag  PULocationID  DOLocationID
#payment_type  fare_amount  extra  mta_tax  tip_amount  tolls_amount
#improvement_surcharge  total_amount  congestion_surcharge  airport_fee
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

#全局设置+初始化
# 中文显示
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
# 创建 outputs 文件夹
os.makedirs("outputs", exist_ok=True)
# 显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

###########################################################        M1 数据预处理
#导入数据
pd.set_option('display.max_columns', None)
trips = pq.read_table('yellow_tripdata_2023-01.parquet')
trips = trips.to_pandas()

#缺失值统计
missing = trips.isnull().sum() #根据是否有空判断数据是否缺失
missing_pct = (trips.isnull().sum() / len(trips)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing,
    '缺失率(%)': missing_pct.round(2)
})

#缺失值处理
trips_clean = trips.dropna()

#异常值统计
#根据业务规则和3σ原则进行统计
anomaly_report = {} #统计各种异常值数量
#1.乘客数异常（出租车乘客数应大于0小于6）
passenger_anomaly = trips_clean[
    (trips_clean['passenger_count'] < 0) |
    (trips_clean['passenger_count'] > 6)
]
anomaly_report['passenger_count'] = len(passenger_anomaly)
#2.行程距离异常（出租车在纽约市内里程应小于100英里）
distance_anomaly = trips_clean[
    (trips_clean['trip_distance'] < 0) |
    (trips_clean['trip_distance'] > 100)
]
anomaly_report['trip_distance'] = len(distance_anomaly)
#3.费用负数异常（各种费用应大于0）
fare_anomaly = trips_clean[
    (trips_clean['fare_amount'] < 0) |
    (trips_clean['extra'] < 0) |
    (trips_clean['mta_tax'] < 0) |
    (trips_clean['tip_amount'] < 0) |
    (trips_clean['tolls_amount'] < 0) |
    (trips_clean['improvement_surcharge'] < 0) |
    (trips_clean['total_amount'] < 0)
]
anomaly_report['费用类负数异常'] = len(fare_anomaly)
#4.时间异常（上车时间应早于下车时间）
time_anomaly = trips_clean[
    trips_clean['tpep_pickup_datetime'] > trips_clean['tpep_dropoff_datetime']
]
anomaly_report['时间异常'] = len(time_anomaly)
#5.3σ异常检测
def detect_outliers_3sigma(series):
    mean = series.mean()
    std = series.std()
    return series[(series < mean - 3*std) | (series > mean + 3*std)]

numeric_cols = ['fare_amount', 'trip_distance', 'passenger_count', 'tip_amount', 'total_amount']
for col in numeric_cols:
    outliers = detect_outliers_3sigma(trips_clean[col])
    anomaly_report[f'{col}_3σ异常'] = len(outliers)

trips_clean = trips_clean[
    (trips_clean['passenger_count'] >= 0) & (trips_clean['passenger_count'] <= 10) &
    (trips_clean['trip_distance'] >= 0) & (trips_clean['trip_distance'] <= 100) &
    (trips_clean['fare_amount'] >= 0) &
    (trips_clean['extra'] >= 0) &
    (trips_clean['mta_tax'] >= 0) &
    (trips_clean['tip_amount'] >= 0) &
    (trips_clean['tolls_amount'] >= 0) &
    (trips_clean['improvement_surcharge'] >= 0) &
    (trips_clean['total_amount'] >= 0) &
    (trips_clean['tpep_pickup_datetime'] <= trips_clean['tpep_dropoff_datetime'])
]
trips_clean['pickup_hour'] = trips_clean['tpep_pickup_datetime'].dt.hour
trips_clean['pickup_weekday'] = trips_clean['tpep_pickup_datetime'].dt.dayofweek  # 0=周一,6=周日
trips_clean['is_weekend'] = trips_clean['pickup_weekday'].apply(lambda x: 1 if x >= 5 else 0)  # 1=周末，0=工作日


###########################################################        M2M3 构建问答函数
# 1. 时段订单量查询
def query_by_hour(hour):
    cnt = len(trips_clean[trips_clean['pickup_hour'] == hour])
    path = "outputs/q&a_hour.png"
    plt.figure(figsize=(6,3))
    plt.bar([hour], [cnt], color='orange')
    plt.title(f"{hour}点订单量")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return f"【结果】{hour}点订单量：{cnt} 单", path

# 2. 上车区域TOP10排名
def top10_locations():
    top = trips_clean['PULocationID'].value_counts().head(10)
    path = "outputs/qa_top10.png"
    plt.figure(figsize=(8,4))
    top.plot(kind='bar')
    plt.title("上车量 TOP10 区域")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    res = "【结果】订单量最高的10个区域：\n"
    for loc, cnt in top.items():
        res += f"区域 {loc}：{cnt} 单\n"
    return res.strip(), path

# 3. 工作日/周末订单对比
def workday_vs_weekend():
    work = len(trips_clean[trips_clean['is_weekend'] == 0])
    weekend = len(trips_clean[trips_clean['is_weekend'] == 1])
    path = "outputs/qa_work_vs_end.png"
    plt.figure(figsize=(6,3))
    plt.bar(['工作日','周末'], [work, weekend], color=['blue','red'])
    plt.title("工作日 vs 周末订单量")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return f"【结果】工作日：{work} 单，周末：{weekend} 单", path

# 4. 预测某区域某时段需求量（随机森林）
# 构建建模数据集
df_model = trips_clean.groupby(['PULocationID', 'pickup_hour', 'is_weekend', 'pickup_weekday']).size().reset_index(name='demand')
X = df_model[['PULocationID', 'pickup_hour', 'is_weekend', 'pickup_weekday']].values
y = df_model['demand'].values
# 划分8:2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 训练随机森林
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
def predict_demand_by_rf(location, hour):
    # 自动判断是否周末、星期几（取该时段整体规律）
    is_weekend = 1 if hour >= 10 and hour <= 23 else 0
    pickup_weekday = 5 if is_weekend == 1 else 2
    # 构造预测特征
    feature = np.array([[location, hour, is_weekend, pickup_weekday]])
    # 随机森林预测
    pred = int(rf_model.predict(feature)[0])
    # 绘制图表
    path = "outputs/qa_rf_predict.png"
    plt.figure(figsize=(6,3))
    plt.bar([f"区域{location}-{hour}点"], [pred], color='green')
    plt.title(f"随机森林预测：区域{location} {hour}点出行需求量")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return f"【随机森林预测结果】区域 {location} 在 {hour} 点预计出行需求量：{pred} 单", path

# 5. 行程距离-车费估算
def estimate_fare(distance):
    fare = 3.2 + distance * 1.8
    path = "outputs/qa_fare.png"
    plt.figure(figsize=(6,3))
    plt.bar([f"{distance}英里"], [fare], color='purple')
    plt.title(f"{distance}英里预估车费")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return f"【费用估算】{distance} 英里行程预估车费：{fare:.2f} 美元", path

def match_question(text):
    text = text.lower()
    # 1. 时段查询
    if any(w in text for w in ["几点", "小时", "时段"]):
        nums = re.findall(r'\d+', text)
        if nums:
            return query_by_hour(int(nums[0]))
    # 2. 区域排名
    if any(w in text for w in ["排名", "top10", "热门区域", "上车最多"]):
        return top10_locations()
    # 3. 工作日周末对比
    if any(w in text for w in ["工作日", "周末", "对比"]):
        return workday_vs_weekend()
    # 4. 随机森林需求预测（核心）
    if any(w in text for w in ["预测", "预计需求量", "出行需求", "随机森林预测"]):
        nums = re.findall(r'\d+', text)
        if len(nums) >= 2:
            return predict_demand_by_rf(int(nums[0]), int(nums[1]))
    # 5. 车费估算
    if any(w in text for w in ["费用", "多少钱", "车费", "预估"]):
        nums = re.findall(r'\d+', text)
        if nums:
            return estimate_fare(float(nums[0]))
    return "【无法识别】请输入正确问题，支持：时段查询/区域排名/工作日周末对比/需求预测/车费估算", ""

# ===================== 4. 自然语言关键词匹配引擎 =====================
def match_question(text):
    text = text.lower()
    # 1. 时段查询
    if any(w in text for w in ["几点", "小时", "时段"]):
        nums = re.findall(r'\d+', text)
        if nums:
            return query_by_hour(int(nums[0]))
    # 2. 区域排名
    if any(w in text for w in ["排名", "top10", "热门区域", "上车最多"]):
        return top10_locations()
    # 3. 工作日周末对比
    if any(w in text for w in ["工作日", "周末", "对比"]):
        return workday_vs_weekend()
    # 4. 随机森林需求预测（核心）
    if any(w in text for w in ["预测", "预计需求量", "出行需求", "随机森林预测"]):
        nums = re.findall(r'\d+', text)
        if len(nums) >= 2:
            return predict_demand_by_rf(int(nums[0]), int(nums[1]))
    # 5. 车费估算
    if any(w in text for w in ["费用", "多少钱", "车费", "预估"]):
        nums = re.findall(r'\d+', text)
        if nums:
            return estimate_fare(float(nums[0]))
    return "【无法识别】请输入正确问题，支持：时段查询/区域排名/工作日周末对比/需求预测/车费估算", ""

# ===================== 5. 命令行循环问答主程序 =====================
def qa_main():
    print("出租车出行智能问答系统 | 随机森林需求量预测版")
    print("支持5类问题：时段查询、区域排名、工作日周末对比、需求预测、车费估算")
    print("示例：17点这个时段有多少订单 | 给出区域排名 | 给出工作日与周末的车流对比 | 预测区域132在18点的需求量 | 5英里车费多少")
    print("输入 exit 退出系统")
    print("="*65)
    while True:
        question = input("\n请输入你的问题：")
        if question.lower() in ["exit", "退出", "quit"]:
            print("✅ 系统已安全退出")
            break
        res, img_path = match_question(question)
        print("\n" + res)
        if img_path:
            print(f"📊 对应可视化图表已保存至：{img_path}")

if __name__ == "__main__":
    qa_main()