import streamlit as st
from transformers import pipeline

# Инициализируем модель
video_cls = pipeline(model="alexrzntsv/videomae-base-finetuned-ucf101-subset")

# Заголовок страницы
st.title("Распознавание классов по видео")

# Drag-and-drop для загрузки видео
uploaded_video = st.file_uploader("Загрузите видеофайл (в формате .avi)", type=["avi"])

# Обработка загруженного видео и получение предсказания
if uploaded_video is not None:
    # Сохраняем загруженное видео в локальный файл
    with open("uploaded_video.avi", "wb") as f:
        f.write(uploaded_video.getbuffer())

    # Получаем предсказание
    st.write("Обработка видео, пожалуйста, подождите...")
    predictions = video_cls("uploaded_video.avi")
    
    # Выводим предсказания на веб-страничку
    st.write("Предсказание класса для видео:")
    st.json(predictions)  # выводим предсказания в формате JSON
