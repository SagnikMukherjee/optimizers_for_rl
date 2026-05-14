import argparse
import os
import json
from functools import partial
from datasets import load_dataset

def example_map_fn(example, idx, process_fn, data_source, ability, split):
    question, prompt, ground_truth = process_fn(example)
    data = {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": ability,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"split": split, "index": idx, "question": question},
    }
    return data

def build_dapo_train_dataset():
    def process_dapo(example):
        question = example["prompt"]
        ground_truth = example["solution"]
        # Standard instruction format for RL training
        prompt = question.strip() + "\n\n" + "Let's think step by step and output the final answer within \\boxed{}."
        return question, prompt, ground_truth

    data_source = "open-r1/DAPO-Math-17k-Processed"
    print(f"Loading the {data_source} dataset from HuggingFace...", flush=True)
    dataset = load_dataset(data_source, "all", split="train")
    
    # CRITICAL: Using "math-dapo" exactly as verl's reward router expects
    map_fn = partial(example_map_fn, process_fn=process_dapo, data_source="math_dapo", ability="Math", split="train")
    dataset = dataset.map(map_fn, with_indices=True, remove_columns=dataset.column_names)
    return dataset

def build_aime2024_dataset():
    def process_aime2024(example):
        question = example["Problem"]
        ground_truth = str(example["Answer"])
        prompt = question.strip() + "\n\n" + "Let's think step by step and output the final answer within \\boxed{}."
        return question, prompt, ground_truth

    data_source = "Maxwell-Jia/AIME_2024"
    print(f"Loading the {data_source} dataset from HuggingFace...", flush=True)
    dataset = load_dataset(data_source, split="train")
    
    # CRITICAL: Using "aime24" exactly as verl's reward router expects
    map_fn = partial(example_map_fn, process_fn=process_aime2024, data_source="aime24", ability="Math", split="test")
    dataset = dataset.map(map_fn, with_indices=True, remove_columns=dataset.column_names)
    return dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local_save_dir", 
        default="/projects/bfwr/yliu80/datasets/dapo_aime", 
        help="The save directory for the preprocessed dataset."
    )
    args = parser.parse_args()
    
    local_save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    # 1. Build and format datasets
    train_dataset = build_dapo_train_dataset()
    test_dataset = build_aime2024_dataset()

    # 2. Save to Parquet
    print(f"Saving datasets to {local_save_dir}...")
    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    # 3. Dump examples for sanity check
    with open(os.path.join(local_save_dir, "train_example.json"), "w") as f:
        json.dump(train_dataset[0], f, indent=2)
    with open(os.path.join(local_save_dir, "test_example.json"), "w") as f:
        json.dump(test_dataset[0], f, indent=2)

    print("Datasets successfully processed and saved!")