# HSE MAS

## Домашки Габидуллин Камиля Маратовича 

### Решение дз-1 в папке hw01

Пример запуска решения (NB: перед запуском надо добавить и заполнить файл `.env` (токен в openrouter). Шаблон можно скопировать из `.env_empty`):
```
python hw01/solve.py
python hw01/solve.py --character sarcastic
python hw01/solve.py --memory summary
python hw01/solve.py --model google/gemini-2.5-flash-preview
```

### Запуск тестов:
```
pytest hw01/test.py -v
```

В файле `solve.ipynb` можно найти примеры запуска