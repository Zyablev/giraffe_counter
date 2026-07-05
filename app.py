import os
import json
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Конфигурация
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
HISTORY_FILE = 'history/history.json'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Загрузка модели YOLOv8
print("Загрузка модели YOLOv8...")
model = YOLO('yolov8n.pt')  # базовая модель
# Для более точной можно использовать yolov8s.pt, yolov8m.pt
print("Модель загружена!")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_to_history(image_name, count, classes_detected, processing_time):
    """Сохранение истории в JSON-файл"""
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            try:
                history = json.load(f)
            except:
                history = []
    
    entry = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'image_name': image_name,
        'giraffe_count': count,
        'classes_detected': classes_detected,
        'processing_time': round(processing_time, 3)
    }
    history.append(entry)
    
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'error': 'Файл не загружен'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Неподдерживаемый формат файла'}), 400
    
    # Сохраняем исходное изображение
    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{timestamp}_{filename}')
    file.save(input_path)
    
    # Читаем изображение
    img = cv2.imread(input_path)
    if img is None:
        return jsonify({'error': 'Не удалось прочитать изображение'}), 400
    
    # Обработка моделью
    start_time = datetime.now()
    results = model(img)
    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    # Визуализация результатов
    result_img = results[0].plot()
    
    # Универсальный поиск жирафов по имени класса
    detected_objects = []
    giraffe_count = 0
    target_class = 'giraffe'  # ищем по имени
    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            detected_objects.append(class_name)
            
            # Ищем жирафа по имени класса (регистронезависимо)
            if target_class in class_name.lower():
                giraffe_count += 1
                print(f"🦒 Найден жираф! ID класса: {cls_id}, имя: {class_name}")
    
    # Сохраняем результат
    result_filename = f'result_{timestamp}.jpg'
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    cv2.imwrite(result_path, result_img)
    
    # Сохраняем в историю
    save_to_history(filename, giraffe_count, detected_objects, processing_time)
    
    # Возвращаем результат
    return jsonify({
        'success': True,
        'giraffe_count': giraffe_count,
        'total_objects': len(detected_objects),
        'classes_detected': detected_objects[:20],  # ограничиваем для ответа
        'result_image': f'static/results/{result_filename}',
        'processing_time': processing_time
    })

@app.route('/history')
def get_history():
    """Получение истории запросов"""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            try:
                history = json.load(f)
                return jsonify(history[-50:])  # последние 50 записей
            except:
                return jsonify([])
    return jsonify([])

@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Очистка истории"""
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return jsonify({'success': True})

@app.route('/export_report')
def export_report():
    """Экспорт отчёта в PDF (используем reportlab)"""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import mm
    
    # Получаем историю
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            try:
                history = json.load(f)
            except:
                history = []
    
    # Создаём PDF
    pdf_path = os.path.join(app.config['RESULT_FOLDER'], f'report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    
    # Заголовок
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Отчёт по учёту жирафов в зоопарке")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 70, f"Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
    c.drawString(50, height - 90, f"Всего записей: {len(history)}")
    
    # Таблица
    y = height - 130
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y, "№")
    c.drawString(80, y, "Время")
    c.drawString(200, y, "Изображение")
    c.drawString(320, y, "Жирафов")
    c.drawString(380, y, "Время обработки")
    
    c.line(50, y - 5, width - 50, y - 5)
    y -= 20
    
    c.setFont("Helvetica", 9)
    for i, entry in enumerate(history[-30:], 1):  # последние 30
        if y < 50:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 9)
        
        c.drawString(50, y, str(i))
        c.drawString(80, y, entry.get('timestamp', '')[:16])
        c.drawString(200, y, entry.get('image_name', '')[:30])
        c.drawString(320, y, str(entry.get('giraffe_count', 0)))
        c.drawString(380, y, f"{entry.get('processing_time', 0)} с")
        y -= 15
    
    c.save()
    
    return send_file(pdf_path, as_attachment=True, download_name=f'giraffe_report_{datetime.now().strftime("%Y%m%d")}.pdf')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)