# src/pdf_parser.py

import fitz  # PyMuPDF
from PIL import Image
from pathlib import Path
import re
import io
import pytesseract
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import pandas as pd # pandas очень удобен для работы с выводом tesseract

try:
    from config import INPUT_PDFS_DIR
except ModuleNotFoundError:
    import sys
    sys.path.append('..')
    from config import INPUT_PDFS_DIR

# --- Инициализация моделей ---
print("Инициализация OCR-модели от Hugging Face (TrOCR)...")
DEVICE = "mps" if torch.cuda.is_available() else "cpu"
print(f"Используемое устройство: {DEVICE}")

# Загружаем процессор и модель TrOCR для кириллицы
# Новые, проверенные и рабочие строки
MODEL_ID = 'sherstpasha99/trocr-base-ru'
processor = TrOCRProcessor.from_pretrained(MODEL_ID)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(DEVICE)

print("Модель TrOCR успешно инициализирована.")


def extract_content_from_pdf(pdf_path: Path) -> list[str]:
    """
    Извлекает текст из PDF, используя Tesseract для детекции и TrOCR для распознавания.
    """
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Критическая ошибка: не удалось открыть файл {pdf_path}: {e}")
        return []

    all_lines_of_text = []
    
    for page_num, page in enumerate(doc):
        print(f"\n--- Обработка страницы {page_num + 1}/{len(doc)} ---")
        
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes())).convert("RGB")

        print("  Шаг 1/2: Поиск текстовых блоков (Tesseract)...")
        try:
            # Получаем детальную информацию о всех словах и их координатах
            d = pytesseract.image_to_data(img, lang='rus', output_type=pytesseract.Output.DATAFRAME)
        except pytesseract.TesseractNotFoundError:
            print("\n!!! КРИТИЧЕСКАЯ ОШИБКА: Tesseract не найден !!!")
            print("Пожалуйста, убедитесь, что вы установили его: brew install tesseract tesseract-lang")
            return []

        print("  Шаг 2/2: Распознавание текста (Hugging Face TrOCR)...")
        
        d = d.dropna(subset=['text'])
        # Группируем слова в строки по их положению на странице
        for _, line_df in d.groupby(['page_num', 'block_num', 'par_num', 'line_num']):
            left = line_df['left'].min()
            top = line_df['top'].min()
            right = (line_df['left'] + line_df['width']).max()
            bottom = (line_df['top'] + line_df['height']).max()
            
            line_image = img.crop((left, top, right, bottom))
            
            # Распознаем обрезанное изображение строки с помощью TrOCR
            pixel_values = processor(images=line_image, return_tensors="pt").pixel_values.to(DEVICE)
            generated_ids = model.generate(pixel_values)
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            all_lines_of_text.append(generated_text)
            
    return all_lines_of_text


# --- Блок для тестирования ---
if __name__ == "__main__":
    
    def test_parser():
        print("\n--- Запуск теста для pdf_parser.py (Tesseract + TrOCR) ---")
        
        test_pdf_filename = "example_article2.pdf" 
        test_pdf_path = INPUT_PDFS_DIR / test_pdf_filename

        INPUT_PDFS_DIR.mkdir(exist_ok=True)
        if not test_pdf_path.exists():
            print(f"!!! ОШИБКА: Тестовый файл не найден: {test_pdf_path}")
            return

        print(f"Обработка файла: {test_pdf_path}")
        extracted_elements = extract_content_from_pdf(test_pdf_path)

        if not extracted_elements:
            print("Не удалось извлечь контент из файла.")
            return

        print("\n--- Результат работы pdf_parser.py ---")
        
        full_text = " ".join(extracted_elements)
        full_text = re.sub(r'\s+', ' ', full_text).strip()
        
        print(f"Извлечено примерно {len(full_text.split())} слов.")
        print("\nПервые 500 символов извлеченного контента:")
        print(full_text[:500] + "...")
        print("\n--- Тест завершен ---")

    test_parser()