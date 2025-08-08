from model.predict_ann_model import predict_real_file

# Sample usage for local testing
file1_path = 'data/train/article_0000/file_1.txt'
file2_path = 'data/train/article_0000/file_2.txt'

result = predict_real_file(file1_path, file2_path)
print("Prediction result:", result)
