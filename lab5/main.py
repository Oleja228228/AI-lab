import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


data = pd.DataFrame(
    {
        "text": [
            "Добавить темную тему в приложение",
            "Реализовать выгрузку отчетов в Excel",
            "Сделать быструю авторизацию через Telegram",
            "Добавить кнопку повтора последнего заказа",
            "Интеграция с календарем Google для планирования задач",
            "Сортировка товаров по возрастанию цены",
            "Добавить видео-инструкцию на главный экран",
            "Автоматические уведомления о скидках",
            "Поддержка английского языка в интерфейсе",
            "Раздел Избранное для частых покупок",
            "Добавить фильтр по датам в историю коммитов",
            "Кастомизация профиля под пользователя",
            "Добавить поиск по артикулу товара",
            "Возможность привязать несколько карт для оплаты",
            "Сделать онлайн-чат техподдержки в приложении",
            "Кнопка Поделиться для карточки товара",
            "Добавить отзывы с фото в карточку товара",
            "Внедрить систему кэшбэка за покупки",
            "Создать раздел FAQ",
            "Добавить сканер штрих-кодов",
            "Приложение падает при открытии корзины",
            "Кнопка оплаты не работает",
            "Не приходит смс-код",
            "Шрифт накладывается в мобильной версии",
            "Пропали данные после обновления",
            "Ошибка 500 при загрузке аватарки",
            "Текст сообщения обрезается",
            "Форма отправки зависает",
            "Не работает поиск",
            "Купон выдает ошибку",
            "Авторизация зависает и крутится лоадер",
            "Ошибка 404 в каталоге товаров",
            "Вылетает приложение при смене пароля",
            "Баланс не обновляется после оплаты",
            "Дублируются товары в корзине",
            "Звук уведомлений не отключается",
            "Ссылка на оплату ведет на пустую страницу",
            "Ошибка сессии при входе",
            "Кнопка назад закрывает приложение",
            "Пропадает текст в комментарии",
        ],
        "category": [1] * 20 + [0] * 20,
    }
)

# 1 — фича
# 0 — баг

X = data["text"]
y = data["category"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)


model_lr = Pipeline(
    [
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)

model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)

print("=" * 60)
print("ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ")
print("=" * 60)

print(classification_report(
    y_test,
    y_pred_lr,
    target_names=["Баг", "Фича"]
))

print("Матрица ошибок:")
print(confusion_matrix(y_test, y_pred_lr))


model_mlp = Pipeline(
    [
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        (
            "clf",
            MLPClassifier(
                hidden_layer_sizes=(50, 20),
                activation="relu",
                solver="adam",
                alpha=0.001,
                max_iter=700,
                random_state=42,
            ),
        ),
    ]
)

model_mlp.fit(X_train, y_train)

y_pred_mlp = model_mlp.predict(X_test)

print("\n" + "=" * 60)
print("НЕЙРОСЕТЬ MLP")
print("=" * 60)

print(classification_report(
    y_test,
    y_pred_mlp,
    target_names=["Баг", "Фича"]
))

print("Матрица ошибок:")
print(confusion_matrix(y_test, y_pred_mlp))


new_ticket = [
    "После обновления приложение вылетает при оплате"
]

print("\n" + "=" * 60)
print("ПРОВЕРКА НОВОГО ТИКЕТА")
print("=" * 60)

print(f"Текст: {new_ticket[0]}\n")


pred_lr = model_lr.predict(new_ticket)[0]
prob_lr = model_lr.predict_proba(new_ticket)[0]

print("Логистическая регрессия:")
print("Тип:", "Фича" if pred_lr == 1 else "Баг")
print(f"Уверенность: {max(prob_lr):.2%}\n")


pred_mlp = model_mlp.predict(new_ticket)[0]
prob_mlp = model_mlp.predict_proba(new_ticket)[0]

print("Нейросеть MLP:")
print("Тип:", "Фича" if pred_mlp == 1 else "Баг")
print(f"Уверенность: {max(prob_mlp):.2%}")