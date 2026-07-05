import pandas as pd
import time
import torch
import numpy as np
from transformers import T5TokenizerFast, T5ForConditionalGeneration
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# 1. Khởi tạo mô hình
T5_MODEL_DIR = "./asl_t5_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(T5_MODEL_DIR).to(device)
model.eval()

# 2. Đọc file Test độc lập vừa được tạo
print(">>> Đang nạp tập 70 câu Test độc lập...")
df_eval = pd.read_csv('t5_evaluation_dataset.csv')
test_dataset = [{"input": row['input_text'], "reference": row['target_text']} for _, row in df_eval.iterrows()]

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
smooth_fn = SmoothingFunction().method1

bleu_scores, rouge1_scores, rouge2_scores, rougeL_scores, latencies = [], [], [], [], []

# 3. Tiến hành suy luận và chấm điểm
for sample in test_dataset:
    inputs = tokenizer("translate Gloss to English: " + sample["input"].lower(), return_tensors="pt", max_length=64, truncation=True).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=64, num_beams=4, early_stopping=True)
    latency = (time.time() - start_time) * 1000
    
    predicted = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    reference = sample["reference"]
    
    # Tính BLEU và ROUGE
    bleu = sentence_bleu([reference.split()], predicted.split(), smoothing_function=smooth_fn)
    rouge_res = scorer.score(reference, predicted)
    
    bleu_scores.append(bleu)
    rouge1_scores.append(rouge_res['rouge1'].fmeasure)
    rouge2_scores.append(rouge_res['rouge2'].fmeasure)
    rougeL_scores.append(rouge_res['rougeL'].fmeasure)
    latencies.append(latency)

# 4. In kết quả cuối cùng
print("\n" + "="*20 + " KẾT QUẢ ĐỊNH LƯỢNG MÔ HÌNH T5 " + "="*20)
print(f" Số câu test: {len(test_dataset)}")
print(f" BLEU Score:  {np.mean(bleu_scores)*100:.2f}%")
print(f" ROUGE-L:     {np.mean(rougeL_scores)*100:.2f}%")
print(f" Tốc độ:      {np.mean(latencies):.2f} ms/câu")
print("=" * 71)