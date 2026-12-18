import regex as re
from collections import defaultdict
from tqdm.contrib.concurrent import process_map


PAT=re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def read_text(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
        return text

def split_by_special(text,special_tokens,drop_special=True):
    if not special_tokens:
        return [text]

    special_tokens=sorted(special_tokens,key=len,reverse=True)

    pattern = '|'.join(re.escape(tok) for tok in special_tokens)
    if not drop_special:pattern=f'({pattern})'

    pattern = re.compile(pattern)
    chunks = pattern.split(text)
    return [c for c in chunks if c ]

def word2byte(word):
    a=list(word.encode('utf-8'))
    return tuple(bytes([i]) for i in a)

def count_word(text):
    word_cnt = defaultdict(int)
    for m in PAT.finditer(text):
        word=m.group(0)
        word_bytes=word2byte(word)
        if len(word_bytes)>=2:
            word_cnt[word_bytes]+=1
    return word_cnt

def merge_dicts(dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k,v in d.items():
            merged[k]+=v
    return merged

def count_pair(word_cnt):
    pair_cnt = defaultdict(int)
    for word_bytes,cnt in word_cnt.items():
        for pair in zip(word_bytes[:-1],word_bytes[1:]):
            pair_cnt[pair]+=cnt
    return pair_cnt

def get_max_pair(pair_cnt):
    max_pair,_=max(pair_cnt.items(),key=lambda x: (x[1],x[0]))
    return max_pair

def get_basic_vocab(special_tokens):
    vocab={token:bytes(token) for token in range(256)}
    for i,token in enumerate(special_tokens):
        token_id=256+1
        vocab[token_id]=token.encode('utf-8')
    return vocab

def apply_merge(word_bytes,merge):
    merged=merge[0]+merge[1]
    i=0
    new_word_bytes=[]
    while i < len(word_bytes):
        if i<len(word_bytes)-1 and word_bytes[i]==merge[0] and word_bytes[i+1]==merge[1]:
            new_word_bytes.append(merged)
            i+=2
        else:
            new_word_bytes.append(word_bytes[i])
            i+=1
    return tuple(new_word_bytes)

def update_cnt(word_cnt,pair_cnt,merge_pair):
    new_word_cnt=defaultdict(int)
    new_pair_cnt=defaultdict(int,pair_cnt)

    for word_bytes,cnt in word_cnt.items():
        old_pairs=list(zip(word_bytes[:-1],word_bytes[1:]))
        if merge_pair not in old_pairs:
            new_word_cnt[word_bytes]+=cnt
            continue

        new_word=apply_merge(word_bytes,merge_pair)
        new_word_cnt[new_word]+=cnt

        for pair in old_pairs:
            new_pair_cnt[pair]-=cnt
            if new_pair_cnt[pair]==0:
                del new_pair_cnt[pair]

        new_pair=list(zip(new_word[:-1],new_word[1:]))
        for p in new_pair:
            new_pair_cnt[p]+=cnt

    return new_word_cnt,new_pair_cnt

def train_bpe(input_path,vocab_size,special_tokens):
    text = read_text(input_path)
    chunks=split_by_special(text,special_tokens,drop_special=True)

    if len(chunks)<4:word_dicts=list(map(count_word,chunks))
    else: word_dicts=process_map(count_word,chunks,chunksize=1)

    word_cnt=merge_dicts(word_dicts)
    pair_cnt=count_pair(word_cnt)

    vocab=get_basic_vocab(special_tokens)
    base_vocab_size=len(vocab)
    n_merges=vocab_size-base_vocab_size

    merges=[]
    for i in range(n_merges):
        max_pair=get_max_pair(pair_cnt)
        merges.append(max_pair)
        vocab[base_vocab_size+i]=max_pair[0]+max_pair[1]
        word_cnt,pair_cnt=update_cnt(word_cnt,pair_cnt,max_pair)
    return vocab,merges

