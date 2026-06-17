
import glob
import os
import threading
from functools import lru_cache
from typing import Callable

_lock = threading.Lock()
_ready = False
_available = False
_warmed = False

_HERE = os.path.dirname(os.path.abspath(__file__))


_RU_TO_COCO = {
    # Люди (включая распространённые падежи)
    "человек": "person", "человека": "person", "человеку": "person",
    "люди": "person", "людей": "person",
    "мужчина": "person", "мужчину": "person",
    "женщина": "person", "женщину": "person",
    "ребёнок": "person", "ребенок": "person", "ребёнка": "person", "ребенка": "person",
    "девочка": "person", "мальчик": "person",
    # Транспорт
    "машина": "car", "машину": "car", "машины": "car",
    "авто": "car", "автомобиль": "car", "автомобиля": "car", "тачка": "car",
    "велосипед": "bicycle", "велосипеда": "bicycle", "велик": "bicycle",
    "мотоцикл": "motorcycle", "мопед": "motorcycle",
    "автобус": "bus", "маршрутка": "bus",
    "грузовик": "truck", "грузовика": "truck", "фура": "truck",
    "поезд": "train", "электричка": "train",
    "самолёт": "aeroplane", "самолет": "aeroplane",
    "лодка": "boat", "корабль": "boat",
    # Животные
    "кошка": "cat", "кошку": "cat", "кот": "cat", "кота": "cat",
    "котёнок": "cat", "котенок": "cat",
    "собака": "dog", "собаку": "dog", "собаки": "dog",
    "пёс": "dog", "пес": "dog", "щенок": "dog",
    "птица": "bird", "птицу": "bird", "ворона": "bird", "голубь": "bird", "воробей": "bird",
    "лошадь": "horse", "конь": "horse",
    "корова": "cow", "овца": "sheep", "медведь": "bear",
    "слон": "elephant", "жираф": "giraffe", "зебра": "zebra",
    # Уличная инфраструктура
    "светофор": "traffic light", "знак": "stop sign", "скамейка": "bench",
    # Бытовое
    "стул": "chair", "диван": "sofa", "кровать": "bed", "стол": "dining table",
    "телевизор": "tv", "ноутбук": "laptop", "компьютер": "laptop",
    "клавиатура": "keyboard", "мышь": "mouse", "телефон": "cell phone",
    "книга": "book", "часы": "clock", "ваза": "vase", "ножницы": "scissors",
    "бутылка": "bottle", "чашка": "cup", "кружка": "cup", "стакан": "cup",
    "тарелка": "plate", "вилка": "fork", "нож": "knife", "ложка": "spoon",
    "сумка": "handbag", "рюкзак": "backpack", "зонт": "umbrella",
    "галстук": "tie", "чемодан": "suitcase",
    # Еда
    "банан": "banana", "яблоко": "apple", "апельсин": "orange",
    "пицца": "pizza", "торт": "cake", "пончик": "donut", "бутерброд": "sandwich",
}

# Служебные слова: на русском — чтобы не звать на них argos зря,
# на английском — чтобы argos-перевод не засорял список классов.
_STOPWORDS = {
    # English (артикли, союзы, частицы)
    "a", "an", "the", "this", "that", "find", "show", "search", "look",
    "to", "for", "of", "and", "or", "with", "without",
    # Russian (команды/связки/предлоги, которые встречаются в запросах)
    "найди", "найти", "ищи", "искать", "поиск", "покажи", "показать",
    "и", "или", "с", "без", "на", "в", "около",
}


def ensure_ready(status_cb: Callable[[str], None] | None = None) -> bool:
    global _ready, _available
    with _lock:
        if _ready:
            return _available
        try:
            from argostranslate import package, translate as argos

            installed_langs = argos.get_installed_languages()
            has_pkg = _check_ru_en(installed_langs)


            if not has_pkg:
                local_model = _find_local_model()
                if local_model:
                    if status_cb:
                        status_cb("Установка пакета перевода из локального файла...")
                    try:
                        package.install_from_path(local_model)
                        installed_langs = argos.get_installed_languages()
                        has_pkg = _check_ru_en(installed_langs)
                    except Exception:
                        pass

            if not has_pkg:
                if status_cb:
                    status_cb("Загрузка пакета перевода ru→en (~100 МБ)...")
                try:
                    package.update_package_index()
                    available_pkgs = package.get_available_packages()
                    pkg = next(
                        (p for p in available_pkgs if p.from_code == "ru" and p.to_code == "en"),
                        None,
                    )
                    if pkg:
                        package.install_from_path(pkg.download())
                        installed_langs = argos.get_installed_languages()
                        has_pkg = _check_ru_en(installed_langs)
                except Exception:
                    pass

            _available = has_pkg
        except Exception:
            _available = False

        _ready = True

    if _available:
        threading.Thread(target=_warmup, args=(status_cb,), daemon=True).start()

    return _available


def _warmup(status_cb: Callable[[str], None] | None = None) -> None:
    global _warmed
    if _warmed:
        return
    try:
        if status_cb:
            status_cb("Прогрев модели перевода (10–60 с)...")
        from argostranslate import translate as argos
        argos.translate("инициализация", "ru", "en")
        _warmed = True
        if status_cb:
            status_cb("Готов к работе.")
    except Exception:
        pass


def _find_local_model() -> str | None:
    candidates = sorted(glob.glob(os.path.join(_HERE, "translate-ru_en-*.argosmodel")))
    if candidates:
        return candidates[-1]  # самая свежая версия по имени
    # Запасной путь — любой *.argosmodel рядом
    any_model = sorted(glob.glob(os.path.join(_HERE, "*.argosmodel")))
    return any_model[-1] if any_model else None


def _check_ru_en(installed_langs) -> bool:
    for lang in installed_langs:
        if lang.code == "ru":
            if any(t.to_lang.code == "en" for t in lang.translations_from):
                return True
    return False


def _is_latin(text: str) -> bool:
    return not any("Ѐ" <= ch <= "ӿ" for ch in text)


@lru_cache(maxsize=256)
def _cached_translate(text: str) -> str:
    from argostranslate import translate as argos
    result = argos.translate(text, "ru", "en")
    return result if result else text


def translate(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    # Прямой словарь
    direct = _RU_TO_COCO.get(text.lower())
    if direct:
        return direct
    # Латиница — нечего переводить
    if _is_latin(text):
        return text
    if not _available:
        return text
    try:
        return _cached_translate(text)
    except Exception:
        return text


def translate_to_classes(query: str) -> tuple:
    query = query.strip()
    if not query:
        return [], ""

    raw_tokens = [t.strip() for t in query.replace(",", " ").split() if t.strip()]
    classes: list = []
    for tok in raw_tokens:
        if tok.lower() in _STOPWORDS:
            continue
        cls = translate(tok)
        words = [w for w in cls.split() if w.lower() not in _STOPWORDS]
        if not words:
            continue
        cleaned = " ".join(words).lower()
        if cleaned and cleaned not in classes:
            classes.append(cleaned)

    pretty = ", ".join(classes)
    return classes, pretty
