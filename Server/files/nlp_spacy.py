import spacy
# pip install spacy
# python -m spacy download en_core_web_sm
# 1. Nạp model ngôn ngữ tiếng Anh của SpaCy
nlp = spacy.load("en_core_web_sm")

def convert_english_to_gloss(english_text):
    # Phân tích cú pháp toàn bộ câu
    doc = nlp(english_text)
    
    time_words = []   # Chứa các từ chỉ thời gian (để đưa lên đầu câu)
    core_words = []   # Chứa các từ mang nghĩa cốt lõi (Chủ ngữ, động từ, tân ngữ)
    
    # Định nghĩa các từ chức năng cần loại bỏ trong ngôn ngữ ký hiệu
    words_to_exclude = {"a", "an", "the", "to", "of", "at", "in", "on", "by", "am", "is", "are", "was", "were", "be", "been", "do", "does", "did"}
    
    for token in doc:
        # Bỏ qua dấu câu (punctuation) và các từ nằm trong danh sách loại trừ
        if token.is_punct or token.text.lower() in words_to_exclude:
            continue
            
        # Lấy gốc từ (Lemma) và chuyển thành chữ in hoa
        lemma_upper = token.lemma_.upper()
        
        # Sửa một số đại từ đặc biệt cho đúng chuẩn Gloss (Ví dụ: I/me -> ME, my -> MY)
        if lemma_upper == "I":
            lemma_upper = "ME"
        elif lemma_upper == "MY":
            lemma_upper = "POSS-MY"
            
        # Kiểm tra nếu từ thuộc nhóm chỉ thời gian (ví dụ: ngày tháng, buổi trong ngày)
        # SpaCy gắn nhãn NER (Named Entity) là 'DATE' hoặc 'TIME', hoặc kiểm tra từ loại cụ thể
        if token.ent_type_ in {"DATE", "TIME"} or token.text.lower() in {"yesterday", "tomorrow", "today", "morning", "night", "afternoon"}:
            if lemma_upper not in time_words:
                time_words.append(lemma_upper)
        else:
            core_words.append(lemma_upper)
            
    # Kết hợp: Ngôn ngữ ký hiệu ưu tiên Thời gian đứng đầu câu -> Từ cốt lõi đứng sau
    final_gloss_list = time_words + core_words
    
    # Nối các từ lại thành chuỗi Gloss hoàn chỉnh
    return " ".join(final_gloss_list)

# --- KHU VỰC THỬ NGHIỆM VỚI CÁC CÂU THỰC TẾ ---
if __name__ == "__main__":
    test_sentences = [
        "The man is sick and he needs to take medicine.",
        "Yesterday, I went to the store and bought an apple.",
        "Where is the bathroom?",
        "My friend is going to leave the restaurant in the morning.",
        "The people are walking to the subway at night."
    ]
    
    print("=" * 60)
    print("   KẾT QUẢ DỊCH NGƯỢC ENGLISH -> ASL GLOSS (DÙNG SPACY)")
    print("=" * 60)
    
    for i, sentence in enumerate(test_sentences, 1):
        gloss_result = convert_english_to_gloss(sentence)
        print(f"{i}. 🇬🇧 Tiếng Anh: {sentence}")
        print(f"   🤟 ASL Gloss: [ {gloss_result} ]")
        print("-" * 60)