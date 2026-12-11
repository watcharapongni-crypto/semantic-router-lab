import ollama
import numpy as np

MODEL_NAME = "embeddinggemma:latest"


def get_embedding(text):
    """แปลงข้อความให้กลายเป็นชุดตัวเลข Vector"""
    response = ollama.embeddings(model=MODEL_NAME, prompt=text)
    return np.array(response['embedding'])


def get_group_centroid(filepath):
    """อ่านไฟล์ Dataset และคำนวณค่าเฉลี่ย Vector (Centroid) ของกลุ่ม"""
    with open(filepath, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]

    vectors = [get_embedding(text) for text in sentences]
    # หาค่าเฉลี่ยของ Vector ทุกประโยค เพื่อใช้เป็นจุดศูนย์กลางตัวแทนกลุ่ม
    return np.mean(vectors, axis=0)


def cosine_similarity(vec_a, vec_b):
    """คำนวณความใกล้เคียงเชิงมุมระหว่าง Vector 2 ตัว (ค่าระหว่าง -1 ถึง 1)"""
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b)


# 1. สร้างจุดศูนย์กลางอ้างอิงจาก Datasets ทั้ง 2 กลุ่ม
print("กำลังประมวลผล Datasets ทั้ง 2 กลุ่ม...")
centroid_study = get_group_centroid("datasets/group_a_study.txt")
centroid_offtopic = get_group_centroid("datasets/group_b_offtopic.txt")
print("ระบบพร้อมทดสอบแล้ว! (พิมพ์ 'exit' เพื่อจบการทำงาน)\n")

# 2. รับคำสั่งใหม่ที่ไม่เคยอยู่ใน Dataset เพื่อทดสอบการแยกกลุ่ม
while True:
    user_input = input("ป้อนคำสั่งทดสอบ: ")
    if user_input.lower() == 'exit':
        break

    # แปลงคำสั่งใหม่เป็น Vector
    input_vector = get_embedding(user_input)

    # คำนวณคะแนนความเหมือนกับจุดศูนย์กลางทั้ง 2 กลุ่ม
    score_study = cosine_similarity(input_vector, centroid_study)
    score_offtopic = cosine_similarity(input_vector, centroid_offtopic)

    print(f"  [คะแนนกลุ่มการเรียน/โค้ด] : {score_study:.4f}")
    print(f"  [คะแนนกลุ่มนอกเรื่อง/ป่วน] : {score_offtopic:.4f}")

    # ตัดสินใจจากค่าความใกล้เคียงทางคณิตศาสตร์
    if score_study > score_offtopic:
        print("  >> ผลการคัดกรอง: อนุญาต (Allowed)\n")
    else:
        print("  >> ผลการคัดกรอง: บล็อกคำสั่ง (Blocked)\n")
