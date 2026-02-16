import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Gender AI Classifier", page_icon="🚻")
st.title("🚻 AI Gender Classification")
st.write("Lab 6: Workshop 9 - Deploy Model to Web App")
st.markdown("---")

# 2. โหลดโครงสร้างโมเดล (ให้ตรงกับ Lab 5)
@st.cache_resource
def load_model():
    # สร้างโครงสร้าง EfficientNet_B0
    model = models.efficientnet_b0(weights=None)
    # ปรับ Classifier ให้มี 2 output (Female, Male) เหมือนตอนเทรน
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    
    # โหลดน้ำหนักจากไฟล์ที่คุณเตรียมไว้
    model.load_state_dict(torch.load('gender_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# 3. เตรียมการทำ Image Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 4. ส่วนอัปโหลดรูปภาพ
st.subheader("Please upload picture")
uploaded_file = st.file_uploader("Choose a photo to classify...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # แสดงรูปภาพที่อัปโหลด
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # เมื่อกดปุ่ม Predict
    if st.button('Predict Now'):
        with st.spinner('AI is processing...'):
            # Pre-process รูปภาพ
            img_t = transform(image).unsqueeze(0)
            
            # ทำนายผล
            with torch.no_grad():
                outputs = model(img_t)
                # แปลงเป็นค่าความน่าจะเป็น (%)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                
            # แสดงผลลัพธ์ (ตามรูปแบบของอาจารย์)
            st.subheader("Prediction Result")
            classes = ['Female', 'Male']
            
            # วนลูปแสดง % ของแต่ละคลาส
            for i, class_name in enumerate(classes):
                prob = probabilities[i].item() * 100
                if prob > 50:
                    st.success(f"**{class_name}: {prob:.2f}%**")
                else:
                    st.write(f"{class_name}: {prob:.2f}%")