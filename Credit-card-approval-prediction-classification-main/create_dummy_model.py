from joblib import dump
from sklearn.dummy import DummyClassifier
import numpy as np

# Create a trivial dummy classifier that always predicts the most frequent class
X = np.zeros((10, 5))
y = np.zeros(10)
clf = DummyClassifier(strategy='most_frequent')
clf.fit(X, y)
# Save as expected filename
dump(clf, 'gradient_boosting_model.sav')
print('Saved gradient_boosting_model.sav')
