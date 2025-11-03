import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import tensorflow as tf
import keras
from keras import layers

print(tf.__version__)

#下载数据集
dataset_path = keras.utils.get_file("auto-mpg.data", "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data")
print(dataset_path)

#使用pandas导入数据集
column_names = ['MPG','Cylinders','Displacement','Horsepower','Weight',
                'Acceleration', 'Model Year', 'Origin']
raw_dataset = pd.read_csv(dataset_path, names=column_names,
                          na_values='?', comment='\t', sep=' ',
                          skipinitialspace=True)
dataset = raw_dataset.copy()
print(dataset.tail())

#数据清洗
print(dataset.isna().sum())#读取数据集包括的未知值

#为了保证初始示例的简单性，删除度到的未知值
''''
MPG             0
Cylinders       0
Displacement    0
Horsepower      6
Weight          0
Acceleration    0
Model Year      0
Origin          0
dtype: int64
'''
dataset =dataset.dropna()

#origin列实际代表分类，而不只是一个数字，这里把它转为独热编码
origin =dataset.pop('Origin')
dataset['USA'] = (origin == 1)*1.0
dataset['Europe'] = (origin == 2)*1.0
dataset['Japan'] = (origin == 3)*1.0
print(dataset.tail())

#将数据集拆分成训练数据集和测试数据集
train_dataset = dataset.sample(frac=0.8,random_state=0)
test_dataset = dataset.drop(train_dataset.index)

#保存数据集供 test.py 使用
train_dataset.to_csv('data/train.csv', index=False)
test_dataset.to_csv('data/test.csv', index=False)
# #快速查看训练集中几对列的联合分布
# sns.pairplot(
#     test_dataset[['MPG','Cylinders','Displacement','Weight']],
#     diag_kind='kde')
# plt.show()

#查看总体的数据统计
train_stats = train_dataset.describe()
train_stats.pop('MPG')
train_stats = train_stats.transpose()
print(train_stats)

#从标签中分离特征
train_labels = train_dataset.pop('MPG')
test_labels = test_dataset.pop('MPG')

#数据规范化
#特征归一化
def norm(x):
    return (x - train_stats['mean']) / train_stats['std']
normed_train_data = norm(train_dataset)
normed_test_data = norm(test_dataset)

#构建模型
def build_model():
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=[len(test_dataset.keys())]),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])
    optimizer = keras.optimizers.RMSprop(0.001)
    model.compile(loss='mse',
                  optimizer=optimizer,
                  metrics=['mae', 'mse'])
    return model
model = build_model()
#检查模型
model.summary()

#试用下这个模型。从训练数据中批量获取‘10’条例子并对这些例子调用 model.predict
example_batch = normed_train_data[:10]
example_results = model.predict(example_batch)
print(example_results)

#训练模型
#通过为每个完成的时期打印一个点来显示训练进度
class PrintDot(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs):
        if epoch % 100 == 0:print('')
        print('.', end='')
EPOCHS = 1000

#早停法
early_stop = keras.callbacks.EarlyStopping(monitor='loss', patience=10)

history = model.fit(
    normed_train_data,train_labels,
    epochs=EPOCHS,
    validation_split=0.2,
    verbose=0,
    callbacks=[PrintDot()]
)
#使用 history 对象中存储的统计信息可视化模型的训练进度
hist = pd.DataFrame(history.history)
hist['epoch'] = history.epoch
hist.tail()

def plot_history(history):
    hist = pd.DataFrame(history.history)
    hist['epoch'] = history.epoch

    plt.figure()
    plt.xlabel('Epoch')
    plt.ylabel('Mean Abs Error [MPG]')
    plt.plot(hist['epoch'], hist['mae'], label='Training Error')
    plt.plot(hist['epoch'], hist['val_mae'], label='Validation Error')
    plt.ylim([0, 5])
    plt.legend()

    plt.figure()
    plt.xlabel('Epoch')
    plt.ylabel('Mean Squared Error [$MPG^2$]')
    plt.plot(hist['epoch'], hist['mse'], label='Training Error')
    plt.plot(hist['epoch'], hist['val_mae'], label='Validation Error')
    plt.ylim([0, 20])
    plt.legend()
    plt.show()

plot_history(history)

loss, mae, mse = model.evaluate(normed_test_data, test_labels, verbose=2)
print('Testing set Mean Abs Error:{:5.2f} MPG'.format(mae))

model.save('MPG_model.keras')