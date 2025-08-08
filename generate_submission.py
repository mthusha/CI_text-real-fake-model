import os
import pandas as pd
from model.predict_ann_model import predict_real_text  

TEST_DIR = "data/test" 
SUBMISSION_CSV = "submission.csv" 

def main():
    results = []
    folders = sorted(os.listdir(TEST_DIR))

    for folder in folders:
        folder_path = os.path.join(TEST_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        file1_path = os.path.join(folder_path, "file_1.txt")
        file2_path = os.path.join(folder_path, "file_2.txt")

        with open(file1_path, "r", encoding="utf-8") as f1, open(file2_path, "r", encoding="utf-8") as f2:
            text1 = f1.read()
            text2 = f2.read()

        prediction, proba = predict_real_text(text1, text2)

        if proba[0] > proba[1]:
            pred_label = 1
        else:
            pred_label = 2

        article_id = int(folder.split('_')[-1])

        results.append({"id": article_id, "real_text_id": pred_label})

        print(f"Processed {folder}: predicted real_text_id = {pred_label} (Confidences: {proba[0]:.4f}, {proba[1]:.4f})")

    results = sorted(results, key=lambda x: x['id'])

    submission_df = pd.DataFrame(results)
    submission_df.to_csv(SUBMISSION_CSV, index=False)
    print(f"\n✅ Submission file saved to {SUBMISSION_CSV}")

if __name__ == "__main__":
    main()
