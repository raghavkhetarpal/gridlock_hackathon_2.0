import pandas as pd

train = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test = pd.read_csv(r'd:\gridathon\dataset\test.csv')

train49 = train[train["day"] == 49]

keys_train = set(
    zip(train49.geohash,
        train49.day,
        train49.timestamp)
)

keys_test = set(
    zip(test.geohash,
        test.day,
        test.timestamp)
)

print(len(keys_test - keys_train))
