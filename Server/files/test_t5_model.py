from transformers import T5TokenizerFast, T5ForConditionalGeneration
import torch
import os

MODEL_PATH = "./asl_t5_model"

print(f">>>> Đang nạp mô hình T5-Small dịch câu từ: {os.path.abspath(MODEL_PATH)}")
tokenizer = T5TokenizerFast.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to("cpu")

def translate_gloss_sequence(gloss_string):
    # Đồng bộ Task Prefix chuẩn tiếng Anh hệ thống giống như lúc Train
    input_text = f"translate Gloss to English: {gloss_string.strip().lower()}"
    
    inputs = tokenizer(input_text, return_tensors="pt").to("cpu")
    
    outputs = model.generate(
        **inputs,
        max_length=32,
        num_beams=5,
        early_stopping=True
    )
    
    final_sentence = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return final_sentence

test_cases = [
    "hello morning leave tomorrow",
    "tomorrow shop i go to now",
    "sick medicine need man",
    "where bathroom"
]

data = [
    'hello morning morning leave leave tomorrow',
    'hello morning now leave tomorrow please',
    'morning leave tomorrow',
    'hello leave',
    'tomorrow shop shop i go to to now now',
    'tomorrow afternoon shop i go to now ok',
    'tomorrow shop i go to',
    'shop i go to now',
    'sick sick medicine need need man',
    'sick medicine urgent need tired man',
    'sick need man',
    'medicine need man',
    'where where bathroom bathroom',
    'excuse me where bathroom please',
    'where',
    'bathroom',
    'lost lost wait need need woman',
    'lost long wait need old woman',
    'wait need woman',
    'lost need',
    'come come tomorrow i i cafeteria',
    'come tomorrow morning i go cafeteria',
    'tomorrow i cafeteria',
    'come tomorrow',
    'friend morning morning leave restaurant restaurant',
    'my friend morning leave local restaurant',
    'friend morning leave',
    'morning leave restaurant',
    'friend need need water water',
    'friend urgently need drink water',
    'friend water',
    'need water',
    'i soon soon elevator arrive arrive',
    'i think soon elevator now arrive',
    'soon elevator arrive',
    'i elevator',
    'woman dizzy dizzy need medicine',
    'poor woman dizzy need emergency medicine',
    'woman need medicine',
    'dizzy need',
    'you you have phone phone',
    'you have ok smart phone',
    'you phone',
    'have phone',
    'sleep sleep hurt man man need',
    'sleep zero hurt man stop need',
    'hurt man need',
    'sleep man',
    'today today people leave elevator elevator',
    'today many people fast leave elevator',
    'people leave elevator',
    'today leave',
    'friend today today arrive bathroom',
    'friend today slow arrive clean bathroom',
    'friend arrive bathroom',
    'today bathroom',
    'night people people walk walk subway',
    'midnight night people walk enter subway',
    'night walk subway',
    'people subway',
    'you see see backpack backpack',
    'you look see black backpack',
    'you see',
    'see backpack',
    'backpack backpack police find find',
    'lost backpack police now find',
    'police find',
    'backpack find',
    'night night i walk shop shop',
    'late night i slow walk shop',
    'i walk shop',
    'night i',
    'i computer computer have have',
    'i new computer already have',
    'computer have',
    'i have',
]

data2 = [
    # Gốc: hello morning leave tomorrow
    'yesterday money morning leave tomorrow school',
    'ok hello urgent morning leave sad help',
    
    # Gốc: tomorrow shop i go to now
    'emergency help shop i go please to now',
    'tomorrow shop work i now sad to sad now',
    
    # Gốc: sick medicine need man
    'sick medicine ok home man ok',
    'work medicine help emergency sad need man',
    
    # Gốc: where bathroom
    'money bathroom emergency now',
    'school where home emergency urgent',
    
    # Gốc: lost wait need woman
    'lost school emergency wait need emergency',
    'lost wait need emergency break ok now',
    
    # Gốc: come tomorrow i cafeteria
    'come tomorrow now i please break',
    'happy help please tomorrow i emergency cafeteria',
    
    # Gốc: friend morning leave restaurant
    'friend morning emergency happy emergency restaurant',
    'friend morning yesterday doctor now school restaurant',
    
    # Gốc: friend need water
    'now friend emergency work water',
    'urgent please need water urgent home',
    
    # Gốc: i soon elevator arrive
    'i school soon elevator sad please',
    'yesterday now soon home elevator emergency arrive',
    
    # Gốc: woman dizzy need medicine
    'woman thanks need home ok medicine',
    'money home dizzy need money ok medicine',
    
    # Gốc: you have phone
    'school you break home phone',
    'emergency work you urgent sad phone',
    
    # Gốc: sleep hurt man need
    'emergency sleep hurt ok yesterday need',
    'sleep please hurt thanks yesterday man doctor',
    
    # Gốc: today people leave elevator
    'please break people leave elevator doctor',
    'happy please people leave urgent please elevator',
    
    # Gốc: friend today arrive bathroom
    'friend break money doctor arrive bathroom',
    'friend now work today arrive ok sad',
    
    # Gốc: night people walk subway
    'night people walk doctor ok emergency',
    'night people emergency school now subway school',
    
    # Gốc: you see backpack
    'sad thanks see yesterday backpack',
    'work work you doctor please backpack',
    
    # Gốc: backpack police find
    'now ok police find now',
    'money school now backpack police home',
    
    # Gốc: night i walk shop
    'work school i walk yesterday shop',
    'night now sad i yesterday sad shop',
    
    # Gốc: i computer have
    'happy money computer money have',
    'school ok thanks computer have work',
]

print("\n" + "="*60)
print(" KẾT QUẢ KIỂM THỬ HỆ THỐNG DỊCH CÂU ASL T5-SMALL (MÔ HÌNH MỚI CHUẨN):")
print("="*60)

for case in data2:
    translated_result = translate_gloss_sequence(case)
    print(f" -> Gloss thô:  [ {case} ]")
    print(f" -> Câu dịch AI: \033[92m{translated_result}\033[0m")
    print("-" * 50)