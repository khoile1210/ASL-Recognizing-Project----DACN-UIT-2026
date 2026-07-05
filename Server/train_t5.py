import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
from datasets import Dataset
import pandas as pd
import os

MODEL_NAME = "t5-small"
DATA_PATH = "t5_train_data.csv"     
OUTPUT_DIR = "./t5_asl_checkpoint"
FINAL_MODEL_DIR = "./asl_t5_model" 
LOG_CSV_PATH = "t5_train_history.csv"

print(">>>> [1/5] Đang khởi tạo mô hình T5-Small và bộ mã hóa Fast Tokenizer...")
tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME) 
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# ❌ ĐÃ LOẠI BỎ ĐOẠN CODE ADD_TOKENS GÂY LỖI DÍNH CHỮ GIỮA CÁC GLOSS

print(">>>> [2/5] Đang nạp dữ liệu và đóng gói Tokenize...")
df = pd.read_csv(DATA_PATH)
dataset = Dataset.from_pandas(df)

def preprocess_function(examples):
    # Đảm bảo đầu vào viết thường hoặc viết hoa nhất quán, loại bỏ khoảng trắng thừa
    # T5 hiểu rất rõ "translate Gloss to English: " nếu các từ phía sau là text tự nhiên
    inputs = ["translate Gloss to English: " + str(doc).strip().lower() for doc in examples["input_text"]]
    targets = [str(doc).strip() for doc in examples["target_text"]]
    
    # Sử dụng truncation và KHÔNG padding cứng ở đây nhằm tối ưu hóa bộ nhớ
    model_inputs = tokenizer(inputs, max_length=64, truncation=True)
    labels = tokenizer(text_target=targets, max_length=64, truncation=True)
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)

# Sử dụng Data Collator chuyên dụng cho Seq2Seq để xử lý padding động và tự động chuyển PAD thành -100 cho Labels
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

print(">>>> [3/5] Cấu hình tham số huấn luyện mạng Transformer...")
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",             
    save_strategy="epoch",             
    learning_rate=1e-4, # Giảm nhẹ lr để tránh phá vỡ kiến trúc pre-train               
    per_device_train_batch_size=16,    
    per_device_eval_batch_size=16,
    num_train_epochs=30, # Tăng nhẹ epoch vì bỏ padding cứng giúp hội tụ mượt hơn             
    weight_decay=0.01,                 
    logging_steps=10,
    save_total_limit=2,                
    predict_with_generate=True, # Bật tính năng sinh văn bản khi eval
    fp16=True if torch.cuda.is_available() else False, 
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=split_dataset["train"],
    eval_dataset=split_dataset["test"],
    data_collator=data_collator,
    processing_class=tokenizer,
)

print("\n>>>> KÍCH HOẠT TIẾN TRÌNH FINE-TUNING T5-SMALL CẢI TIẾN...")
trainer.train()

# Xuất nhật ký train
history_data = trainer.state.log_history
history_df = pd.DataFrame(history_data)
if 'epoch' in history_df.columns:
    history_cleaned = history_df.groupby('epoch').first().reset_index()
    columns_to_keep = ['epoch', 'loss', 'eval_loss', 'learning_rate', 'step']
    available_columns = [col for col in columns_to_keep if col in history_cleaned.columns]
    final_history_df = history_cleaned[available_columns]
else:
    final_history_df = history_df
final_history_df.to_csv(LOG_CSV_PATH, index=False)

print("\n>>>> [4/5] Huấn luyện thành công! Đang đóng gói xuất mô hình ra đĩa...")
model.save_pretrained(FINAL_MODEL_DIR)
tokenizer.save_pretrained(FINAL_MODEL_DIR)
print(f">>>> MÔ HÌNH MỚI ĐÃ ĐƯỢC LƯU TẠI: {os.path.abspath(FINAL_MODEL_DIR)}")