import random
import numpy as np
from collections import defaultdict
import pandas as pd
from tqdm import tqdm

from chunking_mapping_2 import InformationUnitEvaluator


def create_many_to_many_dataset(matched_pairs):
    """
    matched_pairs: list of tuples like [(a1, b1), (a1, b2), (a2, b2), (a3, b1), ...]
    """
    # 1. Remove exact duplicate rows from the input
    unique_pairs = list(set(matched_pairs))
    
    # 2. Map every 'A' to all its valid 'B' partners (to prevent false negatives)
    a_to_valid_b = defaultdict(set)
    for a, b in unique_pairs:
        a_to_valid_b[a].add(b)
        
    # 3. Get a global pool of all unique 'B' items
    all_b_items = list(set(b for _, b in unique_pairs))
    
    dataset = []
    
    for a, b in unique_pairs:
        # Add Positive Pair
        dataset.append((a, b, 1))
        
        # Add Negative Pair: 
        # Pick a random B that is NOT a valid match for this specific 'a'
        while True:
            negative_b = random.choice(all_b_items)
            if negative_b not in a_to_valid_b[a]:
                break
                
        dataset.append((a, negative_b, 0))
        
    return dataset

if __name__ == "__main__":
    file_path = '/mnt/iusers01/fatpou01/compsci01/c89492pd/ontologies/data/example.xlsx'
    sheet_name = "Standard chunking"
    df = pd.read_excel(file_path, sheet_name, usecols=[3, 4, 5, 6 ], header=0, nrows=151)
    print("Column names:", df.columns.tolist())

    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
    df_filled = df.fillna("is", inplace=True)

    df['Combined_1'] = df['key'] + ': ' + df['value']
    df['Combined_2'] = df['role'] + ': ' + df['class']
    df = df[~df["Combined_2"].str.contains("is: is", case=False, na=False)]

    evaluator = InformationUnitEvaluator(
        model_name="sentence-transformers/sentence-t5-xxl",
        threshold=0.8
    )

    matched_pairs = list(zip(df['Combined_1'], df['Combined_2']))
    dataset = create_many_to_many_dataset(matched_pairs)

    tqdm.pandas() 

    results = pd.DataFrame(dataset, columns=["item_a", "item_b", "label"])

    # 2. Replace .apply with .progress_apply
    results['score'] = results.progress_apply(
        lambda row: evaluator._cosine_similarity(row["item_a"], row["item_b"]), 
        axis=1
    )

    # 2. Save to CSV (index=False prevents saving the row numbers)
    results.to_csv("matched_pairs_dataset.csv", index=False)
