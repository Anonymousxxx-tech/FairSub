import pickle

split_file = "datasets/nba/splits_random_stratified_nba.pickle"

with open(split_file, 'rb') as f:
    splits = pickle.load(f)

print(splits)
print(type(splits))