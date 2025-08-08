import os
import numpy as np
import re
import string
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.text_utils import clean_text, tokenize_text


def count_sentences(text):
    return len(re.findall(r'[.!?]', text))

def avg_sentence_length(text):
    sentences = re.split(r'[.!?]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    return sum(len(s.split()) for s in sentences) / len(sentences)

def lexical_richness(text):
    words = tokenize_text(text)
    unique_words = set(words)
    return len(unique_words) / len(words) if words else 0

def punctuation_ratio(text):
    punct_count = sum(1 for char in text if char in string.punctuation)
    return punct_count / len(text) if text else 0

def uppercase_word_ratio(text):
    words = text.split()
    upper_words = [w for w in words if w.isupper()]
    return len(upper_words) / len(words) if words else 0

def flesch_reading_ease(text):
    try:
        return textstat.flesch_reading_ease(text)
    except:
        return 0


def extract_features_from_text(text):
    text = clean_text(text)

    features = {
        'avg_sentence_length': avg_sentence_length(text),
        'lexical_richness': lexical_richness(text),
        'punctuation_ratio': punctuation_ratio(text),
        'uppercase_word_ratio': uppercase_word_ratio(text),
        'flesch_reading_ease': flesch_reading_ease(text),
        'sentence_count': count_sentences(text),
        'word_count': len(text.split())
    }

    return features

def extract_pairwise_features(text1, text2):
    feat1 = extract_features_from_text(text1)
    feat2 = extract_features_from_text(text2)

    feature_vector = []
    for key in feat1:
        feature_vector.append(feat1[key])
        feature_vector.append(feat2[key])
        feature_vector.append(abs(feat1[key] - feat2[key]))  

    return np.array(feature_vector).reshape(1, -1)


def extract_features_from_folder(folder_path):
    file1_path = os.path.join(folder_path, 'file_1.txt')
    file2_path = os.path.join(folder_path, 'file_2.txt')

    with open(file1_path, 'r', encoding='utf-8') as f:
        text1 = f.read()

    with open(file2_path, 'r', encoding='utf-8') as f:
        text2 = f.read()

    return extract_pairwise_features(text1, text2)
