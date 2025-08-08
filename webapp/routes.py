from flask import Blueprint, render_template, request
from model.predict_ann_model import predict_real_text
import sys
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



main = Blueprint('main', __name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@main.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        file1 = request.files['file1']
        file2 = request.files['file2']
        file1_path = os.path.join(UPLOAD_FOLDER, 'file1.txt')
        file2_path = os.path.join(UPLOAD_FOLDER, 'file2.txt')
        file1.save(file1_path)
        file2.save(file2_path)
        result = predict_real_text(file1_path, file2_path)
    return render_template('index.html', result=result)
