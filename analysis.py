import re
import nltk
from collections import Counter
from nltk.util import ngrams

# 确保只下载一次必要的资源
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def preprocess(text):
    """文本预处理：转小写、去标点、分词"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    return tokens

# --- 功能一：结构趋同检测 ---
def repetition_rate(tokens):
    grams = list(ngrams(tokens, 3))
    total = len(grams)
    if total == 0:
        return 0, []
    counter = Counter(grams)
    top10 = counter.most_common(10)
    top_sum = sum(freq for _, freq in top10)
    score = top_sum / total
    top_phrases = [(" ".join(k), v) for k, v in top10]
    return round(score, 4), top_phrases

def template_density(tokens):
    grams = list(ngrams(tokens, 3))
    total = len(grams)
    if total == 0:
        return 0
    unique = len(set(grams))
    density = 1 - (unique / total)
    return round(density, 4)

def structure_analysis(text):
    tokens = preprocess(text)
    rep_score, top_phrases = repetition_rate(tokens)
    temp_density = template_density(tokens)
    structure_index = 0.6 * rep_score + 0.4 * temp_density
    
    if structure_index < 0.10:
        level = "低 (原创性高)"
    elif structure_index < 0.20:
        level = "中等"
    else:
        level = "较高 (疑似模板化)"
        
    return {
        "structure_index": round(structure_index, 4),
        "level": level,
        "top_phrases": top_phrases
    }

# --- 功能二：情态强度分析 ---
def modal_analysis(text):
    text_lower = text.lower()
    tokens = nltk.word_tokenize(text_lower)
    may = tokens.count("may")
    should = tokens.count("should")
    must = tokens.count("must")
    total_modal = may + should + must
    
    if total_modal == 0:
        intensity = 0
    else:
        intensity = (should + must) / total_modal
        
    if intensity < 0.4:
        level = "较弱 (推测性强)"
    elif intensity < 0.7:
        level = "中等"
    else:
        level = "偏高 (命令性强)"
        
    return {
        "may": may,
        "should": should,
        "must": must,
        "intensity": round(intensity, 4),
        "level": level
    }

# --- 功能三：表达多样性分析 ---
def ttr(tokens):
    if len(tokens) == 0:
        return 0
    return round(len(set(tokens)) / len(tokens), 4)

def sentence_length(text):
    sentences = nltk.sent_tokenize(text)
    lengths = [len(nltk.word_tokenize(s)) for s in sentences]
    return lengths

def diversity_analysis(text):
    tokens = preprocess(text)
    diversity = ttr(tokens)
    lengths = sentence_length(text)
    
    if diversity < 0.3:
        level = "较低 (词汇重复)"
    elif diversity < 0.5:
        level = "一般"
    else:
        level = "较高 (词汇丰富)"
        
    return {
        "ttr": diversity,
        "sentence_lengths": lengths,
        "level": level
    }