import matplotlib.pyplot as plt
from keras.models import load_model
import pandas as pd

from MPG_train.train import test_dataset, normed_test_data

model = load_model('MPG_model.keras')
#使用测试集中的数据预测 MPG 值
test_dataset = pd.read_csv('data/test.csv')
test_labels = test_dataset.pop('MPG')
test_predictions = model.predict(normed_test_data).flatten()

plt.scatter(test_labels, test_predictions)
plt.xlabel('True Values [MPG]')
plt.ylabel('Predictions [MPG]')
plt.axis('equal')
plt.axis('square')
plt.xlim([0,plt.xlim()[1]])
plt.ylim([0,plt.ylim()[1]])
_= plt.plot([-100, 100], [-100, 100])
plt.show()

#误差分布
error = test_predictions - test_labels
plt.hist(error, bins=25)
plt.xlabel('Predictions [MPG]')
_= plt.ylabel('Count')
plt.show()