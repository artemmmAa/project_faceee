import cv2
from fer.fer import FER
import os

emotions_ru = {
    'angry': 'Гнев',
    'disgust': 'Отвращение',
    'fear': 'Страх',
    'happy': 'Радость',
    'sad': 'Грусть',
    'surprise': 'Удивление',
    'neutral': 'Нейтрально'
}

def analyze_face(rgb_image, frame_for_drawing, detector):
    result = detector.detect_emotions(rgb_image)
    
    if len(result) == 0:
        return False, "Лицо не найдено"
    
    for face_data in result:
        x, y, w, h = face_data['box']
        emotions = face_data['emotions']
        
        main_emotion = max(emotions, key=emotions.get)
        confidence = emotions[main_emotion]
        
        emotion_ru = emotions_ru.get(main_emotion, main_emotion)
        
        cv2.rectangle(frame_for_drawing, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        text = f"{emotion_ru}: {confidence:.2f}"
        cv2.putText(frame_for_drawing, text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    return True, "Успешно"

def mode_webcam(detector):
    print("Запуск веб-камеры...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: Не удалось открыть камеру!")
        print("   Возможные причины:")
        print("   - У вас нет веб-камеры")
        print("   - Камера занята другим приложением")
        print("   - Драйверы камеры не установлены")
        return
    
    print("Камера запущена!")
    print("Инструкция:")
    print("   - Смотрите в камеру, программа определит вашу эмоцию")
    print("   - Нажмите 'q' на клавиатуре для выхода")
    print("Начинаем...\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Ошибка получения кадра")
            break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        success, message = analyze_face(rgb_frame, frame, detector)
        
        if not success:
            cv2.putText(frame, message, (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Распознавание эмоций - Нажмите 'q' для выхода", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Программа завершена. Спасибо за использование!")

def mode_photo(detector): 
    
    print("Режим работы с фотографией")
    print("Краткая инструкция:")
    print("   - Укажите полный путь к файлу с фотографией")
    print("   - Можно перетащить файл в окно терминала")
    print("   - Пример: C:/Users/user/Desktop/photo.jpg\n")
    
    photo_path = input("Введите сюда путь к фото: ")
    
    photo_path = photo_path.strip('"').strip("'")
    
    if not os.path.exists(photo_path):
        print(f"Ошибка: Файл не найден!")
        print(f"   Искали: {photo_path}")
        print("   Проверьте правильность пути и названия файла")
        return
    
    image = cv2.imread(photo_path)
    if image is None:
        print("Ошибка: Не удалось загрузить изображение!")
        print("   Возможно, файл поврежден или это не картинка")
        return
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    print("Анализ фотографии...")
    result = detector.detect_emotions(rgb_image)
    
    if len(result) == 0:
        print("Не удалось найти лицо на фотографии!")
        print("   Советы:")
        print("   - Лицо должно быть четко видно")
        print("   - Хорошее освещение помогает распознаванию")
        print("   - Человек должен смотреть в камеру")
        return
    
    print(f"Найдено лиц: {len(result)}")
    print("─" * 40)
    
    for i, face_data in enumerate(result):
        x, y, w, h = face_data['box']
        emotions = face_data['emotions']
        
        main_emotion = max(emotions, key=emotions.get)
        confidence = emotions[main_emotion]
        
        emotion_ru = emotions_ru.get(main_emotion, main_emotion)
        
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        text = f"{emotion_ru}: {confidence:.2f}"
        cv2.putText(image, text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        print(f"Лицо {i+1}:")
        print(f"Эмоция: {emotion_ru}")
        print(f"Уверенность: {confidence:.2f} ({confidence*100:.1f}%)")
        
        print(f"Другие варианты:")
        sorted_emotions = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
        for emotion, score in sorted_emotions[1:4]:
            emotion_ru_top = emotions_ru.get(emotion, emotion)
            print(f"      - {emotion_ru_top}: {score:.3f}")
    
    print("\n─" * 40)
    print("Нажмите любую клавишу в окне с фото для выхода...")
    
    cv2.imshow("Результат распознавания эмоций", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\nАнализ завершен. Спасибо за использование!")

def main():
    
    print("=" * 60)
    print("   Проектная работа Савельев Артем Федосова Дарья 31ИС  ")
    print("            Распознование эмоций по лицу")
    print("=" * 60)
    
    print("Загрузка нейросети...")
    
    try:
        detector = FER(mtcnn=True)
        print("Модель успешно загружена!\n")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return
    
    while True:
        print("\n" + "─" * 40)
        print("Выберите удобное для вас решение")
        print("─" * 40)
        print("1)  Веб-камера (в реальном времени)")
        print("2) Фотография (анализ одного снимка)")
        print("3)  Выход")
        print("─" * 40)
        
        choice = input("Ваш выбор (выберите из перечня цифру): ").strip()
        
        if choice == '1':
            mode_webcam(detector)
        elif choice == '2':
            mode_photo(detector)
        elif choice == '3':
            print("Работа завершена")
            break
        else:
            print("Неверный выбор! Пожалуйста, введите 1, 2 или 3.")

if __name__ == "__main__":
    main()