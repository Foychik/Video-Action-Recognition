import streamlit as st
from transformers import pipeline
from moviepy.editor import VideoFileClip
import pandas as pd

# Инициализация модели
video_cls = pipeline(model="alexrzntsv/videomae-base-finetuned-ucf101-subset")

st.title("Распознавание классов по видео")

uploaded_video = st.file_uploader("Загрузите видеофайл (в формате .avi)", type=["avi"])

if uploaded_video is not None:
    
    with open("uploaded_video.avi", "wb") as f:
        f.write(uploaded_video.getbuffer())
    
    
    video = VideoFileClip("uploaded_video.avi")
    video_gif_path = "uploaded_video.gif"
    video.write_gif(video_gif_path)
    
    
    st.image(video_gif_path, caption="Загруженное видео", use_column_width=True)
    
    # Получение предсказаний
    st.write("Обработка видео, пожалуйста, подождите...")
    predictions = video_cls("uploaded_video.avi")
    
    # Преобразование предсказаний в DataFrame для отображения таблицы
    pred_df = pd.DataFrame(predictions)[["label" , "score"]]
    pred_df.columns = ["Label", "Score"]
    
    # Отображение таблицы предсказаний
    st.subheader("Предсказания:")
    st.table(pred_df)
