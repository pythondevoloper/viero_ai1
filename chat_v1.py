from viero_llm_client import ask_model

# (id, savol) — har bir savolga noyob ID
BASE_PROMPTS: list[tuple[int, str]] = [
    (1, "Dasturlashni qayerdan boshlasam bo'ladi?"),
    (2, "IT sohasida qaysi yo'nalishni tanlagan ma'qul?"),
    (3, "Python tilini o'rganish uchun eng yaxshi resurslar qaysilar?"),
    (4, "Sun'iy intellekt nima va u qanday ishlaydi?"),
    (5, "Veb dasturlash uchun qaysi texnologiyalar kerak?"),
]

SYSTEM_PROMPT = (
    "Siz Viero AI yordamchisiz. Foydalanuvchiga o'zbek tilida qisqa, aniq va "
    "tushunarli javob bering."
)


def run_chat():
    print("Viero AI chat. Chiqish uchun 'exit' yozing.\n")
    while True:
        user = input("Siz: ").strip()
        if not user:
            continue
        if user.lower() in {"exit", "quit", "chiqish"}:
            break
        try:
            answer = ask_model(user, system=SYSTEM_PROMPT)
            print(f"Viero: {answer}\n")
        except Exception as e:
            print(f"Xato: {e}\n")


if __name__ == "__main__":
    run_chat()
