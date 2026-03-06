import math
import numpy as npfrom collections import Counter
import re 
import nltk
from nltk import ngrams
nltk.download('punkt')
def calculate_perplexity(text,n=2):
    text=re.sub(r'[^\w\s]','',text.lower())
    tokens=nltk.word_tokenize(text)
    if not tokens: return 0.0
    n_grams=list(ngrams(tokens,n))
    freq_dist=nltk.Freq_Dist(n_grams)
    N=len(n_grams)
    entrophy=-sum(freq_dist[ng]*math.log2(freq_dist[ng]/N)for ng in freq_dist)
    