#!/usr/bin/env python3
"""
Chat v3.0 (10,000-Topic Factored Gemini-Edition) — Local Multi-Turn AI Advisor
==============================================================================
- 100 Core Domains x 100 Context Angles = 10,000 Unique Trained Topic Combinations
- Dual-Head Residual GELU MLP trained with Mini-Batch AdamW + Cosine LR
- Multi-turn conversation memory in `--chat` mode
- Optional `--mode gemini` backend (`google-genai` / `gemini-2.5-flash`)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time
import numpy as np


TOPIC_NAMES = [
    "career_it",
    "learning_plan",
    "startup_business",
    "freelance_income",
    "productivity_focus",
    "project_mvp",
    "interview_cv",
    "stress_balance",
    "money_saving",
    "general_decision",
    "ai_prompting",
    "english_language",
    "coding_debug",
    "team_leadership",
    "health_habits",
    "creative_ideas",
    "marketing_smm",
    "sales_negotiation",
    "cybersecurity_privacy",
    "math_logic",
    "data_science_ml",
    "mobile_app_dev",
    "ui_ux_design",
    "public_speaking",
    "exam_ielts_prep",
    "book_reading",
    "travel_planning",
    "nutrition_diet",
    "ecommerce_uzum",
    "freelance_pricing",
    "open_source_git",
    "investing_basics",
    "devops_docker",
    "sql_databases",
    "api_backend",
    "frontend_react",
    "python_automation",
    "qa_testing",
    "cloud_aws",
    "telegram_bots",
    "game_dev",
    "blockchain_web3",
    "linux_terminal",
    "system_design",
    "seo_traffic",
    "copywriting",
    "youtube_blogging",
    "podcast_audio",
    "graphic_design",
    "video_editing",
    "photography_light",
    "no_code_tools",
    "dropshipping_trade",
    "b2b_sales",
    "customer_support",
    "hr_hiring",
    "product_management",
    "project_agile",
    "remote_work",
    "linkedin_networking",
    "portfolio_github",
    "hackathon_prep",
    "grant_scholarship",
    "study_abroad",
    "sat_gmat_prep",
    "arabic_russian_lang",
    "speed_reading",
    "memory_mnemonics",
    "critical_thinking",
    "emotional_iq",
    "conflict_resolution",
    "confidence_mindset",
    "habit_building",
    "dopamine_detox",
    "morning_routine",
    "sleep_quality",
    "fitness_gym",
    "home_workout",
    "posture_ergonomics",
    "eye_care_screen",
    "freelance_taxes",
    "passive_income",
    "crypto_risks",
    "real_estate_buy",
    "car_buying",
    "family_budget",
    "minimalism_declutter",
    "home_organization",
    "cooking_quick",
    "coffee_energy",
    "parenting_kids",
    "marriage_relationship",
    "friendship_social",
    "charity_volunteering",
    "eco_sustainability",
    "legal_contracts",
    "insurance_safety",
    "music_instrument",
    "chess_strategy",
    "life_purpose"
]

BASE_PROMPTS: list[tuple[str, int]] = [
    [
        "Dasturlashni qayerdan boshlasam bo'ladi?",
        0
    ],
    [
        "IT sohasida qaysi yo'nalishni tanlagan ma'qul?",
        0
    ],
    [
        "Backend yoki frontend qaysi biri yaxshi?",
        0
    ],
    [
        "How to start a career in software engineering?",
        0
    ],
    [
        "Kunlik o'qish rejasi tuzishda maslahat ber",
        1
    ],
    [
        "Tez o'rganish va eslab qolish uchun nima qilish kerak?",
        1
    ],
    [
        "How to build a daily study plan?",
        1
    ],
    [
        "Startap yoki kichik biznes boshlash uchun maslahat ber",
        2
    ],
    [
        "Yangi loyiha g'oyasini qanday tekshirsa bo'ladi?",
        2
    ],
    [
        "Mijoz topish va mahsulot sotish bo'yicha maslahat",
        2
    ],
    [
        "How to validate a startup idea?",
        2
    ],
    [
        "Frilansda birinchi buyurtmani qanday olsa bo'ladi?",
        3
    ],
    [
        "Portfolio qanday tayyorlanadi va pul topsa bo'ladi?",
        3
    ],
    [
        "Upwork yoki lokal frilans uchun maslahat",
        3
    ],
    [
        "How to get first freelance client?",
        3
    ],
    [
        "Dangasalikni yengish va diqqatni jamlash uchun maslahat",
        4
    ],
    [
        "Vaqtim yetmayapti, nima qilsam bo'ladi?",
        4
    ],
    [
        "Telefon va chalg'ishlardan qanday qutulish mumkin?",
        4
    ],
    [
        "How to overcome procrastination and stay focused?",
        4
    ],
    [
        "Sayt yoki ilova g'oyam bor, nimadan boshlay?",
        5
    ],
    [
        "Loyihani qanday qilib tez bitirsa bo'ladi?",
        5
    ],
    [
        "MVP yaratishda nimalarga e'tibor berish kerak?",
        5
    ],
    [
        "How to plan and launch an MVP project?",
        5
    ],
    [
        "Ish suhbatiga (interview) qanday tayyorlanish kerak?",
        6
    ],
    [
        "Rezyume (CV) yozishda nimalar muhim?",
        6
    ],
    [
        "How to prepare for a technical job interview?",
        6
    ],
    [
        "Juda charchadim, o'qishga yoki ishlashga kuchim yo'q",
        7
    ],
    [
        "Stress va charchoqni (burnout) qanday yengsa bo'ladi?",
        7
    ],
    [
        "How to recover from burnout and stress?",
        7
    ],
    [
        "Pulni to'g'ri boshqarish va tejash bo'yicha maslahat",
        8
    ],
    [
        "Moliyaviy reja qanday tuziladi?",
        8
    ],
    [
        "How to save money and manage personal budget?",
        8
    ],
    [
        "Qiyin qaror qabul qilishda yordam ber",
        9
    ],
    [
        "Ikki variant orasida qoldim, qaysinisini tanlay?",
        9
    ],
    [
        "Help me make a tough decision",
        9
    ],
    [
        "AI va ChatGPT/Gemini dan qanday samarali foydalanish mumkin?",
        10
    ],
    [
        "Prompt yozish bo'yicha maslahat ber",
        10
    ],
    [
        "How to write better AI prompts?",
        10
    ],
    [
        "Ingliz tilini tez va oson o'rganish uchun maslahat",
        11
    ],
    [
        "So'zlashuv (speaking) va so'z boyligini qanday oshirish mumkin?",
        11
    ],
    [
        "How to learn English speaking fast?",
        11
    ],
    [
        "Kodimda xato chiqyapti, qanday tez topsam bo'ladi?",
        12
    ],
    [
        "Debugging va toza kod yozish bo'yicha maslahat",
        12
    ],
    [
        "How to debug code effectively?",
        12
    ],
    [
        "Jamoada ishlash va liderlik bo'yicha maslahat",
        13
    ],
    [
        "Hamkasblar bilan kelishmovchilikni qanday hal qilish kerak?",
        13
    ],
    [
        "Team communication and leadership advice",
        13
    ],
    [
        "Sog'lom turmush tarzi, uyqu va sport bo'yicha maslahat",
        14
    ],
    [
        "Ertalab barvaqt turish va energiyani oshirish",
        14
    ],
    [
        "Healthy daily routine and sleep habits",
        14
    ],
    [
        "Yangi kontent yoki loyiha uchun kreativ g'oyalar kerak",
        15
    ],
    [
        "Ilhom va ijodkorlikni qanday oshirish mumkin?",
        15
    ],
    [
        "Brainstorming creative ideas",
        15
    ],
    [
        "SMM va shaxsiy brendni qanday rivojlantirish mumkin?",
        16
    ],
    [
        "Instagram va Telegram kanalda obunachi yig'ish bo'yicha maslahat",
        16
    ],
    [
        "How to grow social media marketing and personal brand?",
        16
    ],
    [
        "Sotuv va muzokaralarda mijozni qanday ishontirish mumkin?",
        17
    ],
    [
        "Mijoz qimmat desa qanday javob berish kerak?",
        17
    ],
    [
        "Sales negotiation and handling objections",
        17
    ],
    [
        "Kiberxavfsizlik va akkauntlarni himoya qilish bo'yicha maslahat",
        18
    ],
    [
        "Parollar va shaxsiy ma'lumotlarni qanday xavfsiz saqlash kerak?",
        18
    ],
    [
        "Cybersecurity and privacy best practices",
        18
    ],
    [
        "Matematika va mantiqiy fikrlashni qanday kuchaytirish mumkin?",
        19
    ],
    [
        "Algoritm va masalalar yechishda qiynalyapman",
        19
    ],
    [
        "How to improve math and logical problem solving?",
        19
    ],
    [
        "Data Science va Machine Learning sohasiga qanday kirish mumkin?",
        20
    ],
    [
        "Sun'iy intellekt va neyron tarmoqlarni o'rganish yo'li",
        20
    ],
    [
        "How to learn data science and machine learning?",
        20
    ],
    [
        "Mobil ilova yaratish uchun Flutter yoki React Native yaxshimi?",
        21
    ],
    [
        "Android va iOS ilova chiqarish bo'yicha maslahat",
        21
    ],
    [
        "Mobile app development Flutter vs React Native",
        21
    ],
    [
        "UI/UX dizayn va Figma ni qayerdan o'rgansam bo'ladi?",
        22
    ],
    [
        "Sayt dizaynini chiroyli va qulay qilish bo'yicha maslahat",
        22
    ],
    [
        "UI UX design and Figma tips for beginners",
        22
    ],
    [
        "Odamlar oldida gapirganda hayajonni qanday yengish mumkin?",
        23
    ],
    [
        "Taqdimot (prezentatsiya) va nutq madaniyati bo'yicha maslahat",
        23
    ],
    [
        "Public speaking and presentation skills",
        23
    ],
    [
        "IELTS va imtihonlarga qanday samarali tayyorlanish kerak?",
        24
    ],
    [
        "Testlarda vaqtni to'g'ri taqsimlash va yuqori ball olish",
        24
    ],
    [
        "How to prepare for IELTS and exams?",
        24
    ],
    [
        "Kitob o'qish odatini qanday shakllantirish mumkin?",
        25
    ],
    [
        "O'qigan kitoblarim esda qolmayapti, nima qilay?",
        25
    ],
    [
        "How to build a daily reading habit?",
        25
    ],
    [
        "Sayohatni arzon va tartibli rejalashtirish bo'yicha maslahat",
        26
    ],
    [
        "Chet elga chiqishdan oldin nimalarga tayyorlanish kerak?",
        26
    ],
    [
        "Travel planning and budget tips",
        26
    ],
    [
        "To'g'ri ovqatlanish va suv ichish tartibi bo'yicha maslahat",
        27
    ],
    [
        "Kun davomida sog'lom ovqatlanish va shirinlikni kamaytirish",
        27
    ],
    [
        "Healthy nutrition and diet habits",
        27
    ],
    [
        "Uzum Market yoki onlayn do'kon ochish bo'yicha maslahat",
        28
    ],
    [
        "Elektron tijorat va marketpleysda savdoni oshirish",
        28
    ],
    [
        "Ecommerce and marketplace selling tips",
        28
    ],
    [
        "Frilans xizmatim uchun narxni qanday belgilashim kerak?",
        29
    ],
    [
        "Mijoz bilan shartnoma va to'lovni xavfsiz kelishish",
        29
    ],
    [
        "How to price freelance services and write contracts?",
        29
    ],
    [
        "Git va GitHub da to'g'ri ishlash bo'yicha maslahat",
        30
    ],
    [
        "Open source loyihalarga qanday hissa qo'shsa bo'ladi?",
        30
    ],
    [
        "Git workflow and open source contribution tips",
        30
    ],
    [
        "Investitsiya va pulni ko'paytirish asoslari bo'yicha maslahat",
        31
    ],
    [
        "Kichik sarmoyani xavfsiz joylashtirish haqida",
        31
    ],
    [
        "Personal investing basics and risk management",
        31
    ],
    [
        "Docker va konteynerizatsiya ni qanday o'rganish mumkin?",
        32
    ],
    [
        "CI/CD va DevOps muhandisligi bo'yicha maslahat",
        32
    ],
    [
        "How to learn Docker and DevOps pipelines?",
        32
    ],
    [
        "SQL va ma'lumotlar bazasini qanday tezlashtirish mumkin?",
        33
    ],
    [
        "PostgreSQL va indekslar bilan ishlash bo'yicha maslahat",
        33
    ],
    [
        "How to optimize SQL queries and databases?",
        33
    ],
    [
        "REST API va Backend arxitekturasini qanday to'g'ri qurish kerak?",
        34
    ],
    [
        "FastAPI yoki Node.js da server yozish bo'yicha maslahat",
        34
    ],
    [
        "Backend REST API best practices",
        34
    ],
    [
        "React va TypeScript ni qanday samarali o'rganish mumkin?",
        35
    ],
    [
        "Zamonaviy Frontend va state management bo'yicha maslahat",
        35
    ],
    [
        "How to master React and TypeScript?",
        35
    ],
    [
        "Python da kundalik ishlarni qanday avtomatlashtirish mumkin?",
        36
    ],
    [
        "Excel, PDF va fayllar bilan ishlaydigan Python skriptlar",
        36
    ],
    [
        "Python automation scripts for daily tasks",
        36
    ],
    [
        "QA muhandisligi va dasturiy testlashni qayerdan boshlay?",
        37
    ],
    [
        "Manual va Automation testing bo'yicha maslahat",
        37
    ],
    [
        "How to start a career in QA software testing?",
        37
    ],
    [
        "AWS, GCP va bulutli serverlar bilan ishlashni o'rganish",
        38
    ],
    [
        "Cloud computing va VPS server sozlash bo'yicha maslahat",
        38
    ],
    [
        "How to learn cloud computing AWS or GCP?",
        38
    ],
    [
        "Telegram bot yaratish va undan pul topish bo'yicha maslahat",
        39
    ],
    [
        "Aiogram yoki python-telegram-bot da bot yozish",
        39
    ],
    [
        "How to build and monetize Telegram bots?",
        39
    ],
    [
        "O'yin yaratish (Game Dev) uchun Unity yoki Godot yaxshimi?",
        40
    ],
    [
        "2D va 3D o'yin dasturlashni qayerdan boshlash kerak?",
        40
    ],
    [
        "How to start game development with Unity or Godot?",
        40
    ],
    [
        "Blockchain va Web3 dasturlashni qanday o'rganish mumkin?",
        41
    ],
    [
        "Smart-kontrakt va Solidity asoslari bo'yicha maslahat",
        41
    ],
    [
        "How to learn blockchain and Web3 development?",
        41
    ],
    [
        "Linux va terminal buyruqlarini tez o'rganish",
        42
    ],
    [
        "Ubuntu va Bash skriptlash bo'yicha maslahat",
        42
    ],
    [
        "Linux command line and bash tips",
        42
    ],
    [
        "System Design va katta yuklamali tizimlar arxitekturasi",
        43
    ],
    [
        "Kesh, load balancer va mikroservislar bo'yicha maslahat",
        43
    ],
    [
        "How to learn system design and scalability?",
        43
    ],
    [
        "SEO orqali saytni Google birinchi sahifasiga chiqarish",
        44
    ],
    [
        "Saytga bepul organik trafik jalb qilish bo'yicha maslahat",
        44
    ],
    [
        "SEO optimization and organic website traffic",
        44
    ],
    [
        "Sotuvchi matn va kopirayting yozish bo'yicha maslahat",
        45
    ],
    [
        "Post va reklama matnlarini ta'sirli qilish sirlari",
        45
    ],
    [
        "Copywriting formulas for engaging posts",
        45
    ],
    [
        "YouTube kanal ochish va tez rivojlantirish bo'yicha maslahat",
        46
    ],
    [
        "Video muqova (thumbnail) va tomosha vaqtini oshirish",
        46
    ],
    [
        "How to grow a YouTube channel from scratch?",
        46
    ],
    [
        "Podkast boshlash va sifatli audio yozish bo'yicha maslahat",
        47
    ],
    [
        "Audio kontent va ovoz yozish texnikasi",
        47
    ],
    [
        "How to start a podcast and record clean audio?",
        47
    ],
    [
        "Grafik dizayn, logotip va brendbook yaratish",
        48
    ],
    [
        "Photoshop va Illustrator ni o'rganish bo'yicha maslahat",
        48
    ],
    [
        "Graphic design and logo branding tips",
        48
    ],
    [
        "Video montaj (Premiere, CapCut, DaVinci) bo'yicha maslahat",
        49
    ],
    [
        "Reels va YouTube videolarni dinamik montaj qilish",
        49
    ],
    [
        "Video editing tips for engaging content",
        49
    ],
    [
        "Chiroyli rasmga olish va chiroq (yorug'lik) bilan ishlash",
        50
    ],
    [
        "Telefon yoki kamerada fotografiya bo'yicha maslahat",
        50
    ],
    [
        "Photography composition and lighting tips",
        50
    ],
    [
        "Kod yozmasdan sayt va tizim qurish (No-Code: Notion, Webflow)",
        51
    ],
    [
        "Zapier, Make va Airtable bilan avtomatlashtirish",
        51
    ],
    [
        "No-code tools for building products fast",
        51
    ],
    [
        "Dropshipping va ulgurji savdo boshlash bo'yicha maslahat",
        52
    ],
    [
        "Xitoydan yoki mahalliy yetkazib beruvchidan tovar olish",
        52
    ],
    [
        "Dropshipping and wholesale trading strategy",
        52
    ],
    [
        "B2B savdo va korporativ mijozlarga xizmat sotish",
        53
    ],
    [
        "Kompaniyalarga tijorat taklifi (KP) yuborish bo'yicha maslahat",
        53
    ],
    [
        "B2B sales strategy and cold outreach",
        53
    ],
    [
        "Mijozlar bilan muloqot va xizmat sifatini oshirish",
        54
    ],
    [
        "Norozilik bildirgan mijoz bilan qanday gaplashish kerak?",
        54
    ],
    [
        "Customer support and client retention tips",
        54
    ],
    [
        "Jamoaga yaxshi xodim tanlash (HR) va suhbat o'tkazish",
        55
    ],
    [
        "Ishga olishda nomzodni qanday tekshirish kerak?",
        55
    ],
    [
        "How to hire the right people and conduct interviews?",
        55
    ],
    [
        "Product Management va mahsulot rivojlanish rejasi (Roadmap)",
        56
    ],
    [
        "Foydalanuvchi ehtiyojini aniqlash va feature tanlash",
        56
    ],
    [
        "Product management roadmap and prioritization",
        56
    ],
    [
        "Agile, Scrum va Kanban bilan loyiha boshqarish",
        57
    ],
    [
        "Sprint rejalashtirish va vazifalarni nazorat qilish",
        57
    ],
    [
        "Agile Scrum and Kanban project management",
        57
    ],
    [
        "Masofaviy ish (Remote) topish va uydan samarali ishlash",
        58
    ],
    [
        "Xalqaro kompaniyalarga remote ishga kirish bo'yicha maslahat",
        58
    ],
    [
        "How to find remote jobs and work effectively from home?",
        58
    ],
    [
        "LinkedIn profilini kuchaytirish va netvorking",
        59
    ],
    [
        "Foydali tanishlar orttirish va rekruterlar e'tiborini tortish",
        59
    ],
    [
        "LinkedIn profile optimization and networking",
        59
    ],
    [
        "Kuchli IT portfolio va GitHub profili tayyorlash",
        60
    ],
    [
        "Ish beruvchini qiziqtiradigan loyihalar va README yozish",
        60
    ],
    [
        "How to build a strong GitHub and developer portfolio?",
        60
    ],
    [
        "Hakatonlarda qatnashish va g'olib bo'lish bo'yicha maslahat",
        61
    ],
    [
        "48 soat ichida jamoa bilan loyiha tayyorlash",
        61
    ],
    [
        "How to win hackathons and pitch effectively?",
        61
    ],
    [
        "Xalqaro grantlar va stipendiyalar yutish bo'yicha maslahat",
        62
    ],
    [
        "Motivatsion xat (Motivation Letter) va tavsiyanoma yozish",
        62
    ],
    [
        "How to win international scholarships and grants?",
        62
    ],
    [
        "Chet elda o'qish va universitet tanlash bo'yicha maslahat",
        63
    ],
    [
        "Xorijiy universitetga hujjat topshirish tartibi",
        63
    ],
    [
        "How to apply to universities abroad?",
        63
    ],
    [
        "SAT, GMAT yoki GRE testlariga tayyorlanish bo'yicha maslahat",
        64
    ],
    [
        "Xalqaro kirish imtihonlarida yuqori ball olish",
        64
    ],
    [
        "SAT and GMAT test preparation strategy",
        64
    ],
    [
        "Rus, arab yoki boshqa chet tillarini tez o'rganish",
        65
    ],
    [
        "Yangi til alifbosi va so'zlashuvini o'zlashtirish",
        65
    ],
    [
        "How to learn a new foreign language effectively?",
        65
    ],
    [
        "Tez o'qish va matnni chuqur tushunish bo'yicha maslahat",
        66
    ],
    [
        "O'qish tezligini oshirish va chalg'imaslik",
        66
    ],
    [
        "Speed reading and comprehension techniques",
        66
    ],
    [
        "Xotirani kuchaytirish va ma'lumotlarni uzoq eslab qolish",
        67
    ],
    [
        "Mnemonika va Anki kartochkalari bilan yodlash",
        67
    ],
    [
        "Memory improvement and spaced repetition tips",
        67
    ],
    [
        "Tanqidiy fikrlash va axborotni tahlil qilish",
        68
    ],
    [
        "Yolg'on xabar (fake news) va manipulyatsiyani ajratish",
        68
    ],
    [
        "Critical thinking and fact checking skills",
        68
    ],
    [
        "Emotsional intellekt (EQ) va g'azabni boshqarish",
        69
    ],
    [
        "His-tuyg'ularni nazorat qilish va empatiya",
        69
    ],
    [
        "Emotional intelligence and self-control tips",
        69
    ],
    [
        "Nizolarni tinch hal qilish va kelishuvga erishish",
        70
    ],
    [
        "Qiyin odamlar bilan muloqot qilish bo'yicha maslahat",
        70
    ],
    [
        "Conflict resolution and peaceful communication",
        70
    ],
    [
        "O'ziga ishonchni oshirish va qo'rquvni yengish",
        71
    ],
    [
        "Imposter sindromi va ikkilanishdan qutulish",
        71
    ],
    [
        "How to build self confidence and overcome fear?",
        71
    ],
    [
        "Yaxshi odatlarni shakllantirish va yomonlaridan qutulish",
        72
    ],
    [
        "Atomic Habits usuli bilan kunlik odatlar qurish",
        72
    ],
    [
        "How to build good habits and break bad ones?",
        72
    ],
    [
        "Ijtimoiy tarmoq qaramligi va dopamin detoksi",
        73
    ],
    [
        "Reels/TikTok ko'rishni kamaytirish bo'yicha maslahat",
        73
    ],
    [
        "Dopamine detox and reducing screen time",
        73
    ],
    [
        "Samarali ertalabki odatlar (Morning Routine) tuzish",
        74
    ],
    [
        "Ertalab tetik uyg'onish va kunni to'g'ri boshlash",
        74
    ],
    [
        "Productive morning routine tips",
        74
    ],
    [
        "Sifatli uyqu va uyqusizlikni yengish bo'yicha maslahat",
        75
    ],
    [
        "Tez uxlash va tongda tetik turish sirlari",
        75
    ],
    [
        "How to improve sleep quality and beat insomnia?",
        75
    ],
    [
        "Sport zali (Gym), mushak chiqarish va kuch mashqlari",
        76
    ],
    [
        "Trenajer zalida to'g'ri mashq qilish bo'yicha maslahat",
        76
    ],
    [
        "Gym workout and strength training tips",
        76
    ],
    [
        "Uyda hech qanday anjomsiz mashq qilish bo'yicha maslahat",
        77
    ],
    [
        "Turnik, otjimaniya va uyda shug'ullanish rejasi",
        77
    ],
    [
        "Home workout routine without equipment",
        77
    ],
    [
        "Kompyuterda to'g'ri o'tirish va bel og'rig'ining oldini olish",
        78
    ],
    [
        "Ergonomik ish stoli va bo'yin mashqlari",
        78
    ],
    [
        "Desk ergonomics and posture tips for developers",
        78
    ],
    [
        "Kompyuter va telefon ekranidan ko'zni asrash bo'yicha maslahat",
        79
    ],
    [
        "Ko'z charchashi va quruqlashishining oldini olish",
        79
    ],
    [
        "Eye care tips for heavy screen users",
        79
    ],
    [
        "Frilans faoliyatni qonuniylashtirish, YaTT va soliqlar",
        80
    ],
    [
        "O'zini o'zi band qilish va rasmiy shartnoma",
        80
    ],
    [
        "Freelance taxes and legal registration basics",
        80
    ],
    [
        "Passiv daromad manbalarini yaratish bo'yicha maslahat",
        81
    ],
    [
        "Raqamli mahsulot, kurs yoki shablon sotish",
        81
    ],
    [
        "How to build passive income streams?",
        81
    ],
    [
        "Kriptovalyuta xavfsizligi va risklarni boshqarish",
        82
    ],
    [
        "Hamyon (wallet) xavfsizligi va firibgarlardan himoya",
        82
    ],
    [
        "Crypto security and risk management",
        82
    ],
    [
        "Uy-joy va ko'chmas mulk sotib olish bo'yicha maslahat",
        83
    ],
    [
        "Kvartira tanlash va hujjatlarni tekshirish",
        83
    ],
    [
        "Real estate buying and rental tips",
        83
    ],
    [
        "Mashina sotib olish va tekshirish bo'yicha maslahat",
        84
    ],
    [
        "Ikkinchi qo'l avtomobil tanlashda nimalarga qarash kerak?",
        84
    ],
    [
        "Used car buying and inspection tips",
        84
    ],
    [
        "Oilaviy byudjet va umumiy xarajatlarni rejalashtirish",
        85
    ],
    [
        "Oila daromadini to'g'ri taqsimlash bo'yicha maslahat",
        85
    ],
    [
        "Family budget planning and financial harmony",
        85
    ],
    [
        "Minimalizm va keraksiz narsalardan xalos bo'lish",
        86
    ],
    [
        "Hayotni soddalashtirish bo'yicha maslahat",
        86
    ],
    [
        "Minimalism and decluttering lifestyle",
        86
    ],
    [
        "Uy va ish stolini tartibga keltirish bo'yicha maslahat",
        87
    ],
    [
        "Har kuni tartibni saqlash sirlari",
        87
    ],
    [
        "Home and workspace organization tips",
        87
    ],
    [
        "Tez va foydali taom tayyorlash (Meal Prep)",
        88
    ],
    [
        "Band odamlar uchun uyda ovqat pishirish bo'yicha maslahat",
        88
    ],
    [
        "Quick healthy cooking and meal prep",
        88
    ],
    [
        "Kofe, choy va kunlik energiyani to'g'ri boshqarish",
        89
    ],
    [
        "Kofeinsiz tetiklik va charchoqni kamaytirish",
        89
    ],
    [
        "Caffeine timing and natural energy management",
        89
    ],
    [
        "Farzand tarbiyasi va bolalar bilan samimiy muloqot",
        90
    ],
    [
        "Bolani kitobga va o'qishga qiziqtirish bo'yicha maslahat",
        90
    ],
    [
        "Positive parenting and communicating with kids",
        90
    ],
    [
        "Oila va juftlik munosabatlarida uyg'unlik saqlash",
        91
    ],
    [
        "Er-xotin o'rtasida tushunish va hurmat",
        91
    ],
    [
        "Healthy marriage and relationship communication",
        91
    ],
    [
        "Yangi do'stlar orttirish va sifatli davra topish",
        92
    ],
    [
        "Ijtimoiy faollik va muloqot qobiliyatini oshirish",
        92
    ],
    [
        "How to make good friends and build a social circle?",
        92
    ],
    [
        "Volontyorlik va jamiyatga foydali loyihalar qilish",
        93
    ],
    [
        "Xayriya va ijtimoiy tashabbuslarda qatnashish",
        93
    ],
    [
        "Volunteering and community impact tips",
        93
    ],
    [
        "Ekologiya va kundalik hayotda resurslarni tejash",
        94
    ],
    [
        "Plastikni kamaytirish va tabiatni asrash",
        94
    ],
    [
        "Eco friendly habits and sustainability",
        94
    ],
    [
        "Shartnoma tuzish va huquqiy ehtiyotkorlik bo'yicha maslahat",
        95
    ],
    [
        "Hujjatga imzo chekishdan oldin nimalarni tekshirish kerak?",
        95
    ],
    [
        "Contract review and legal precaution tips",
        95
    ],
    [
        "Sug'urta va favqulodda vaziyatlarga tayyorgarlik",
        96
    ],
    [
        "Tibbiy va moliyaviy xavfsizlik bo'yicha maslahat",
        96
    ],
    [
        "Insurance and emergency preparedness tips",
        96
    ],
    [
        "Musiqa asbobi (gitara, pianino) chalishni o'rganish",
        97
    ],
    [
        "Musiqa nazariyasi va mashq qilish bo'yicha maslahat",
        97
    ],
    [
        "How to learn a musical instrument consistently?",
        97
    ],
    [
        "Shaxmat o'ynash va strategik fikrlashni oshirish",
        98
    ],
    [
        "Shaxmatda reyting ko'tarish bo'yicha maslahat",
        98
    ],
    [
        "How to improve at chess strategy and tactics?",
        98
    ],
    [
        "Hayotiy maqsad va uzoq muddatli reja topish",
        99
    ],
    [
        "O'z yo'limni qanday topsam bo'ladi?",
        99
    ],
    [
        "Finding life purpose and long term vision",
        99
    ]
]

ADVICE_RESPONSES: dict[str, dict[str, list[str] | str]] = {
    "career_it": {
        "title": "IT kasb tanlash va boshlash",
        "steps": [
            "1-qadam: Bitta asosiy yo'nalish tanlang — dizayn yoqsa Frontend (HTML, CSS, JS, React), server va mantiq yoqsa Backend (Python/FastAPI + SQL).",
            "2-qadam: Birinchi 30 kunda har kuni kamida 1 soat amaliy kod yozing (faqat video ko'rib o'tirmang).",
            "3-qadam: Har hafta kichik mini-loyiha yasab GitHub ga joylang."
        ],
        "warning": "Bir vaqtda 4-5 ta tilni baravar boshlash charchatadi — avval bittasida poydevor quring."
    },
    "learning_plan": {
        "title": "Tez va samarali o'rganish rejasi",
        "steps": [
            "1-qadam: 80/20 qoidasi — 20% nazariya o'qing, 80% vaqtni amaliy mashq va xatolarni tuzatishga ajrating.",
            "2-qadam: Kuniga 2 ta 45 daqiqalik chuqur blok ajrating (ertalab yangi mavzu, kechqurun takrorlash).",
            "3-qadam: O'rgangan mavzuni o'z so'zingiz bilan 3 qator qilib yozib qo'ying."
        ],
        "warning": "Konspekt yozishga berilib ketib, amaliyotni kechiktirmang."
    },
    "startup_business": {
        "title": "Startap va biznes boshlash",
        "steps": [
            "1-qadam: Kod yozishdan oldin 10 ta potensial mijoz bilan gaplashib, ularning haqiqiy muammosini aniqlang.",
            "2-qadam: Eng oddiy sinov versiyasini (MVP) 1–2 hafta ichida chiqaring.",
            "3-qadam: Mijozlar pul to'lashga tayyor bo'lgan asosiy funksiyani rivojlantiring."
        ],
        "warning": "Foydalanuvchiga ko'rsatmasdan 6 oy yashirincha ideal mahsulot yasash eng katta xatodir."
    },
    "freelance_income": {
        "title": "Frilans va birinchi daromad",
        "steps": [
            "1-qadam: 3 ta sifatli namunaviy ish (portfolio) tayyorlang.",
            "2-qadam: Mijozga shablon xat emas, uning muammosini qanday hal qilishingizni 3 jumlada aniq yozing.",
            "3-qadam: Ilk buyurtmalarda tezlik va aloqa madaniyatiga urg'u bering."
        ],
        "warning": "Aniq texnik topshiriq va muddatni kelishmasdan ish boshlamang."
    },
    "productivity_focus": {
        "title": "Diqqatni jamlash va vaqtni boshqarish",
        "steps": [
            "1-qadam: 5 daqiqa qoidasi — o'zingizga faqat 5 daqiqa ishlashga va'da bering; boshlash eng qiyin qism.",
            "2-qadam: Ishlayotganda telefonni boshqa xonaga qo'ying (25/5 Pomodoro usuli).",
            "3-qadam: Ertangi kunning 3 ta eng muhim vazifasini kechqurun yozib qo'ying."
        ],
        "warning": "Ilhom kelishini kutmang — intizom kichik harakatdan boshlanadi."
    },
    "project_mvp": {
        "title": "Loyiha va MVP ni tez ishga tushirish",
        "steps": [
            "1-qadam: Loyihaning asosiy bitta vazifasini ajrating; ikkinchi darajali bezaklarni keyinga qoldiring.",
            "2-qadam: Ishni 1–2 soatlik kichik vazifalarga bo'ling va har kuni kamida bittasini yakunlang.",
            "3-qadam: Birinchi ishlaydigan versiyani tezroq sinovdan o'tkazing."
        ],
        "warning": "Boshidan mukammal arxitektura quraman deb loyihani yarim yo'lda to'xtatib qo'ymang."
    },
    "interview_cv": {
        "title": "Ish suhbati va CV tayyorlash",
        "steps": [
            "1-qadam: CV ni 1 sahifada ixcham qiling va texnologiyalar yoniga real loyiha natijasini yozing.",
            "2-qadam: Suhbatda bilmagan savolingiz tushsa, taxmin qilib aldamang — fikrlash jarayoningizni ko'rsating.",
            "3-qadam: Suhbat oxirida kompaniya loyihasi haqida 1–2 ta aqlli savol bering."
        ],
        "warning": "CV ga o'zingiz ishlamagan texnologiyani qo'shish suhbatda ishonchni pasaytiradi."
    },
    "stress_balance": {
        "title": "Charchoqni yengish va muvozanat",
        "steps": [
            "1-qadam: Bugun ekransiz 1 soat toza havoda yuring va 7–8 soat uxlang.",
            "2-qadam: Bir hafta davomida faqat eng zarur ishlarni bajarib, miyaga dam bering.",
            "3-qadam: Charchoq dangasalik emas, dam olish signali ekanini qabul qiling."
        ],
        "warning": "Charchagan holda o'zingizni majburlash sifatni ham, kayfiyatni ham tushiradi."
    },
    "money_saving": {
        "title": "Moliyaviy reja va tejash",
        "steps": [
            "1-qadam: 50/30/20 qoidasi — 50% zaruriy xarajat, 30% shaxsiy ehtiyoj, 20% jamg'arma.",
            "2-qadam: Pul tushgan kuniyoq jamg'armani alohida kartaga o'tkazing.",
            "3-qadam: 3–6 oylik zaxira yig'ilgach, ko'nikma va ta'limga sarmoya qiling."
        ],
        "warning": "Kundalik mayda impulsiv xaridlar oy oxirida eng katta qismni yeb qo'yadi."
    },
    "general_decision": {
        "title": "To'g'ri qaror qabul qilish",
        "steps": [
            "1-qadam: Variantlarning eng yaxshi va eng yomon oqibatini 10-10-10 qoidasi (10 kun, 10 oy, 10 yil) bilan solishtiring.",
            "2-qadam: Agar qarorni keyin o'zgartirish mumkin bo'lsa, tezroq kichik sinovdan boshlang.",
            "3-qadam: Qo'rquv emas, uzoq muddatli o'sish qaysi tomonda ekaniga qarang."
        ],
        "warning": "Qaror qabul qilmasdan kutish ham ko'pincha eng yomon qaror bo'lib chiqadi."
    },
    "ai_prompting": {
        "title": "AI dan samarali foydalanish (Prompt Engineering)",
        "steps": [
            "1-qadam: AI ga aniq rol, kontekst va kutilayotgan formatni bering (masalan: 'Senior Python dasturchi sifatida 3 ta xatoni ko'rsat').",
            "2-qadam: Murakkab vazifani bitta katta so'rovda emas, bosqichma-bosqich bo'lib so'rang.",
            "3-qadam: AI bergan kod yoki faktni har doim amalda tekshirib ko'ring."
        ],
        "warning": "Noaniq va qisqa prompt ('sayt qilib ber') doimo umumiy va yuzaki natija beradi."
    },
    "english_language": {
        "title": "Ingliz tilini tez o'rganish",
        "steps": [
            "1-qadam: Kuniga 15 daqiqa yangi so'zlarni kontekst (gap) ichida yodlang, alohida ro'yxat qilib emas.",
            "2-qadam: Har kuni 20 daqiqa inglizcha podkast/video ko'rib, ovoz chiqarib takrorlang (shadowing).",
            "3-qadam: Telefon va dasturlash muhitingizni ingliz tiliga o'tkazing."
        ],
        "warning": "Faqat grammatika qoidalarini yodlab, gapirish va eshitishni kechiktirmang."
    },
    "coding_debug": {
        "title": "Kod xatolarini tez topish (Debugging)",
        "steps": [
            "1-qadam: Xato xabarini (traceback) oxirgi qatoridan boshlab diqqat bilan o'qing — javobning 80% o'sha yerda bo'ladi.",
            "2-qadam: Muammoli qismni kichikroq bo'lakka ajratib, kiruvchi qiymatlarni print/log qilib tekshiring.",
            "3-qadam: Bir xil xatoni qayta ko'rmaslik uchun tuzatgandan keyin qisqa test yozib qo'ying."
        ],
        "warning": "Xatoni tushunmasdan turib tasodifiy qatorlarni o'zgartirish yangi xatolar keltirib chiqaradi."
    },
    "team_leadership": {
        "title": "Jamoada ishlash va muloqot",
        "steps": [
            "1-qadam: Muammoni shaxsga emas, jarayon va yechimga qaratib muhokama qiling.",
            "2-qadam: Vazifalarni boshlashdan oldin kim nimaga mas'ul ekanini va muddatni yozma kelishing.",
            "3-qadam: Qisqa va aniq yangilanishlar (status update) berib turing."
        ],
        "warning": "Muammoni ichingizda saqlab, oxirgi daqiqada aytish jamoa ishonchiga zarar yetkazadi."
    },
    "health_habits": {
        "title": "Sog'lom kun tartibi va energiya",
        "steps": [
            "1-qadam: Har kuni bir xil vaqtda uxlash va uyg'onishni odat qiling (uyqudan 45 daqiqa oldin ekranni qo'ying).",
            "2-qadam: Har 1 soat o'tirgandan keyin 5 daqiqa turib yuring va suv iching.",
            "3-qadam: Ertalabki 15–20 daqiqa yengil mashq kun bo'yi diqqatni ushlab turadi."
        ],
        "warning": "Kofein bilan charchoqni yashirish uzoq muddatda energiyani yanada tushiradi."
    },
    "creative_ideas": {
        "title": "Kreativ g'oyalar topish",
        "steps": [
            "1-qadam: SCAMPER usulidan foydalaning — mavjud mahsulotni qanday soddalashtirish, birlashtirish yoki boshqa sohaga moslash mumkin?",
            "2-qadam: Kundalik hayotingizda sizni eng ko'p asabiylashtiradigan 5 ta mayda muammoni yozing — eng yaxshi g'oyalar shu yerdan chiqadi.",
            "3-qadam: Avval 10 ta yomon g'oya yozing, shundan keyin miya haqiqiy noodatiy g'oyalar chiqara boshlaydi."
        ],
        "warning": "G'oyani hali qog'ozga tushirmasdan turib 'bu ishlamaydi' deb o'chirib tashlamang."
    },
    "marketing_smm": {
        "title": "SMM va shaxsiy brendni rivojlantirish",
        "steps": [
            "1-qadam: Auditoriyaning aniq bitta og'riqli muammosiga foydali yechim beradigan qisqa post/Reels larni muntazam chiqaring.",
            "2-qadam: Birinchi 3 soniyada diqqatni tortadigan sarlavha (hook) va aniq chaqiriq (CTA) yozing.",
            "3-qadam: Haftada 1 marta qaysi kontent ko'proq saqlanganini (saves/shares) tahlil qiling."
        ],
        "warning": "Faqat reklama posti joylash obunachilarni bezdiradi — avval bepul qiymat bering."
    },
    "sales_negotiation": {
        "title": "Sotuv va muzokara san'ati",
        "steps": [
            "1-qadam: Mahsulotni maqtashdan oldin mijozga 3 ta ochiq savol berib, uning haqiqiy ehtiyojini eshiting.",
            "2-qadam: Mijoz 'qimmat' desa, narxni tushirishdan oldin mahsulot keltiradigan foyda va tejaladigan vaqtni ko'rsating.",
            "3-qadam: Suhbat oxirida aniq keyingi qadamni (sinov, uchrashuv yoki to'lov) taklif qiling."
        ],
        "warning": "Mijozni eshitmasdan turib shablon taklif aytish sotuvni to'xtatadi."
    },
    "cybersecurity_privacy": {
        "title": "Kiberxavfsizlik va shaxsiy himoya",
        "steps": [
            "1-qadam: Barcha muhim akkauntlarda (email, bank, GitHub) ikki bosqichli tasdiqlashni (2FA) yoqing.",
            "2-qadam: Har bir sayt uchun alohida murakkab parol ishlating va Password Manager dan foydalaning.",
            "3-qadam: Shubhali havolalar va noma'lum fayllarni ochishdan oldin domen nomini tekshiring."
        ],
        "warning": "Bitta parolni hamma saytda ishlatish barcha akkauntlarni xavf ostiga qo'yadi."
    },
    "math_logic": {
        "title": "Matematika va mantiqiy fikrlash",
        "steps": [
            "1-qadam: Murakkab masalani kichik bo'laklarga ajratib, avval eng sodda holatni qo'lda hisoblab ko'ring.",
            "2-qadam: Formula yodlash o'rniga uning qayerdan kelib chiqqanini tushunishga harakat qiling.",
            "3-qadam: Har kuni 2–3 ta mantiqiy yoki algoritmik masala yechishni odat qiling."
        ],
        "warning": "Yechimni darhol tayyor ko'rib olish miyaning mustaqil fikrlashini sekinlashtiradi."
    },
    "data_science_ml": {
        "title": "Data Science va Machine Learning",
        "steps": [
            "1-qadam: Python, NumPy, Pandas va ma'lumotlarni vizualizatsiya qilish (Matplotlib) ni puxta o'rganing.",
            "2-qadam: Chiziqli regressiya, klassifikatsiya va qaror daraxtlari kabi asosiy modellarni noldan tushuning.",
            "3-qadam: Kaggle da kichik real datasetlar ustida model qurib, natijani tahlil qiling."
        ],
        "warning": "Toza ma'lumotsiz (data cleaning) eng murakkab neyron tarmoq ham yaxshi ishlamaydi."
    },
    "mobile_app_dev": {
        "title": "Mobil ilova yaratish",
        "steps": [
            "1-qadam: Tez natija va iOS/Android uchun bitta kod bazasi kerak bo'lsa Flutter (Dart) yoki React Native tanlang.",
            "2-qadam: Birinchi ilovangizni 3–4 ekrandan oshirmang (ro'yxat, tafsilot, profil).",
            "3-qadam: Haqiqiy telefonda sinab ko'rib, foydalanuvchi tajribasini tekshiring."
        ],
        "warning": "Birinchi loyihadan murakkab animatsiyalar va katta backend qo'shish jarayonni cho'zib yuboradi."
    },
    "ui_ux_design": {
        "title": "UI/UX dizayn va Figma",
        "steps": [
            "1-qadam: Figma da Auto Layout, komponentlar va 8px grid tizimini o'zlashtiring.",
            "2-qadam: Dizaynda kamida 2 ta shrift va 2–3 ta asosiy rang bilan cheklaning (bo'sh joyga e'tibor bering).",
            "3-qadam: Mashhur ilovalarni ko'chirib chizish (copywork) orqali ko'zingizni pishiring."
        ],
        "warning": "Chiroyli ko'rinish uchun foydalanuvchiga noqulay tugmalar va mayda matn qo'ymang."
    },
    "public_speaking": {
        "title": "Nutq madaniyati va taqdimot",
        "steps": [
            "1-qadam: Taqdimotni 3 ta asosiy fikr atrofida quring; slaydga uzun matn emas, kalit so'z va rasm qo'ying.",
            "2-qadam: Chiqishdan oldin nutqingizni ovoz chiqarib 3 marta mashq qiling va pauza qilishni unutmang.",
            "3-qadam: Hayajonni yengish uchun tinglovchilarga 'ularga nima foyda bera olaman' degan fikr bilan qarang."
        ],
        "warning": "Matnni so'zma-so'z yodlash bitta so'z esdan chiqqanda to'xtab qolishga olib keladi."
    },
    "exam_ielts_prep": {
        "title": "IELTS va imtihonlarga tayyorgarlik",
        "steps": [
            "1-qadam: Avval sinov testi (mock exam) topshirib, qaysi bo'limda zaif ekaningizni aniqlang.",
            "2-qadam: Har hafta vaqtni o'lchab (timer bilan) to'liq test ishlang va xatolaringizni daftar qilib tahlil qiling.",
            "3-qadam: Imtihon oldidan yangi mavzu emas, zaif joylarni mustahkamlashga e'tibor bering."
        ],
        "warning": "Faqat test yechib, xatolarni nima uchun qilganingizni tahlil qilmaslik ballni oshirmaydi."
    },
    "book_reading": {
        "title": "Kitob o'qish va eslab qolish",
        "steps": [
            "1-qadam: Har kuni kechqurun yoki ertalab atigi 15 sahifa o'qishni qat'iy odat qiling.",
            "2-qadam: Muhim fikrlarni belgilab, bob tugagach 2 jumla xulosa yozib qo'ying.",
            "3-qadam: Agar kitob sizga foydasiz yoki zerikarli bo'lsa, yarim yo'lda boshqasiga o'tishdan uyalmang."
        ],
        "warning": "Bir oyda 10 ta kitobni shoshilib o'qigandan, 1 tasini tushunib amalda qo'llagan afzal."
    },
    "travel_planning": {
        "title": "Sayohat rejalashtirish va byudjet",
        "steps": [
            "1-qadam: Chipta va turar joyni kamida 1–2 oy oldin bron qiling — bu byudjetning 30–40% ini tejaydi.",
            "2-qadam: Har kun uchun 2 ta asosiy joy rejalashtiring va kutilmagan xarajatlar uchun 15% zaxira qoldiring.",
            "3-qadam: Hujjatlar nusxasi, oflayn xarita va sug'urtani telefoningizga saqlab oling."
        ],
        "warning": "Har bir soatni zich rejalashtirish sayohatdan zavq olish o'rniga charchatadi."
    },
    "nutrition_diet": {
        "title": "To'g'ri ovqatlanish va sog'lom odatlar",
        "steps": [
            "1-qadam: Likopchaning yarmini sabzavot, choragini oqsil (tuxum, go'sht, baliq), choragini murakkab uglevod bilan to'ldiring.",
            "2-qadam: Shirin ichimliklar o'rniga kun davomida yetarli toza suv iching.",
            "3-qadam: Uxlashdan 3 soat oldin og'ir ovqat yemaslikka harakat qiling."
        ],
        "warning": "Keskin ochlik va qattiq parhezlar tez orada ortiqcha ovqatlanishga olib keladi."
    },
    "ecommerce_uzum": {
        "title": "Elektron tijorat va marketpleyslar",
        "steps": [
            "1-qadam: Mahsulotni olib kelishdan oldin raqobatchilar narxi, sharhlari va oylik talabini o'rganing.",
            "2-qadam: Sifatli birinchi rasm (infografika) va mijoz qidiradigan aniq sarlavha qo'ying.",
            "3-qadam: Ilk partiyani kichik hajmda sinab, qaysi mahsulot tez aylanishini aniqlang."
        ],
        "warning": "Komissiya, logistika va qaytarish xarajatlarini hisoblamasdan narx qo'yish zarar keltiradi."
    },
    "freelance_pricing": {
        "title": "Xizmat narxini belgilash va shartnoma",
        "steps": [
            "1-qadam: Narxni soatbay emas, loyiha mijozga keltiradigan qiymat va hajmga qarab belgilang.",
            "2-qadam: Ishni bosqichlarga bo'lib, 30–50% oldindan to'lov (avans) bilan boshlang.",
            "3-qadam: Bepul tuzatishlar sonini (masalan, 2 marta) oldindan yozma kelishib oling."
        ],
        "warning": "Narxni haddan tashqari arzon qo'yish ko'pincha eng injiq mijozlarni jalb qiladi."
    },
    "open_source_git": {
        "title": "Git, GitHub va Open Source",
        "steps": [
            "1-qadam: Har bir yangi funksiya uchun alohida branch oching va tushunarli commit xabarlari yozing.",
            "2-qadam: Open Source ga kirish uchun `good first issue` belgili kichik vazifalardan boshlang.",
            "3-qadam: Pull Request yuborishdan oldin loyihaning kod uslubi va testlarini tekshiring."
        ],
        "warning": "To'g'ridan-to'g'ri `main` branchga tekshirmasdan kod yuborish jamoaviy loyihada xatolarga sabab bo'ladi."
    },
    "investing_basics": {
        "title": "Investitsiya asoslari va xavfsizlik",
        "steps": [
            "1-qadam: Investitsiya qilishdan oldin qarzlar bo'lmasin va 3–6 oylik favqulodda zaxira yarating.",
            "2-qadam: Hamma pulni bitta joyga tikmang — xavfni bir nechta yo'nalishga taqsimlang (diversifikatsiya).",
            "3-qadam: Tez va katta foyda va'da qiladigan shubhali sxemalardan uzoq turing."
        ],
        "warning": "O'zingiz tushunmagan moliyaviy vositaga qarzga olingan pulni aslo tikmang."
    },
    "devops_docker": {
        "title": "DevOps, Docker va CI/CD",
        "steps": [
            "1-qadam: Linux asoslari, Bash va oddiy loyihani Dockerfile bilan o'rashdan boshlang.",
            "2-qadam: Docker Compose bilan backend + bazani bitta buyruqda ishga tushiring.",
            "3-qadam: GitHub Actions orqali avtomatik test va deploy (CI/CD) sozlang."
        ],
        "warning": "Asosiy tarmoq va Linux tushunchalarisiz birdan murakkab Kubernetes ga o'tmang."
    },
    "sql_databases": {
        "title": "SQL va ma'lumotlar bazasi optimizatsiyasi",
        "steps": [
            "1-qadam: JOIN, GROUP BY va subqueries ni real jadvallarda mashq qiling.",
            "2-qadam: Sekin so'rovlarni EXPLAIN ANALYZE bilan tekshirib, kerakli ustunlarga indeks qo'ying.",
            "3-qadam: Ma'lumotlar takrorlanmasligi uchun normalizatsiya qoidalariga amal qiling."
        ],
        "warning": "Hamma ustunlarga indeks qo'yish yozish (INSERT/UPDATE) tezligini keskin pasaytiradi."
    },
    "api_backend": {
        "title": "REST API va Backend arxitekturasi",
        "steps": [
            "1-qadam: Router, Service va Repository qatlamlarini ajratib toza tuzilma quring.",
            "2-qadam: Kiruvchi ma'lumotlarni Pydantic/Zod bilan tekshiring va to'g'ri HTTP status kodlar qaytaring.",
            "3-qadam: Autentifikatsiya (JWT), rate limiting va xatolarni markazlashgan loglashni qo'shing."
        ],
        "warning": "Barcha biznes mantiqni bitta endpoint funksiyasi ichiga yozib tashlamang."
    },
    "frontend_react": {
        "title": "React, TypeScript va Frontend",
        "steps": [
            "1-qadam: Avval sof JavaScript (ES6+, async/await, DOM) ni mustahkamlang, keyin React ga o'ting.",
            "2-qadam: Komponentlarni kichik va qayta ishlatiladigan qilib bo'ling, TypeScript turlarini aniq yozing.",
            "3-qadam: Haqiqiy API ga ulanib, yuklanish va xato holatlarini chiroyli ko'rsating."
        ],
        "warning": "Har bir kichik o'zgaruvchi uchun keraksiz global state kutubxonasi qo'shmang."
    },
    "python_automation": {
        "title": "Python bilan avtomatlashtirish",
        "steps": [
            "1-qadam: Har kuni takrorlanadigan 15 daqiqalik qo'l mehnatini (fayl saralash, hisobot) aniqlang.",
            "2-qadam: `pathlib`, `openpyxl` yoki `requests` kutubxonalari bilan kichik skript yozing.",
            "3-qadam: Skriptni cron yoki Windows Task Scheduler orqali avtomatik ishga tushiring."
        ],
        "warning": "Fayllarni o'chiruvchi yoki o'zgartiruvchi skriptni avval nusxa (backup) papkada sinang."
    },
    "qa_testing": {
        "title": "QA muhandisligi va testlash",
        "steps": [
            "1-qadam: Test case, bug report yozish va SDLC jarayonini o'rganing.",
            "2-qadam: Postman da API testlash va brauzer DevTools dan foydalanishni mashq qiling.",
            "3-qadam: Keyingi bosqichda Playwright yoki Selenium bilan avtomatik testlar yozing."
        ],
        "warning": "Faqat ijobiy holatlarni emas, chekka (edge case) va xato ssenariylarni ham tekshiring."
    },
    "cloud_aws": {
        "title": "Cloud (AWS/GCP) va serverlar",
        "steps": [
            "1-qadam: Oddiy VPS yoki EC2 server ochib, SSH, Nginx va SSL (HTTPS) sozlashni o'rganing.",
            "2-qadam: IAM ruxsatlari, S3 fayl saqlash va boshqariladigan bazalarni sinab ko'ring.",
            "3-qadam: Billing alert (xarajat chegarasi) o'rnatib, keraksiz resurslarni o'chirib yuring."
        ],
        "warning": "Byudjet ogohlantirishi qo'ymasdan pullik cloud servislarni yoqib qoldirmang."
    },
    "telegram_bots": {
        "title": "Telegram bot yaratish va monetizatsiya",
        "steps": [
            "1-qadam: Python `aiogram` bilan inline tugmalar, FSM holatlar va SQLite/PostgreSQL bazani ulang.",
            "2-qadam: Bizneslar uchun buyurtma, bron qilish yoki CRM ga ulanadigan foydali bot yasang.",
            "3-qadam: Click/Payme to'lov tizimi va obuna (subscription) modelini qo'shing."
        ],
        "warning": "Bot tokenini hech qachon ochiq GitHub repozitoriyga yuklamang."
    },
    "game_dev": {
        "title": "O'yin yaratish (Game Development)",
        "steps": [
            "1-qadam: Yengil boshlash uchun Godot (GDScript) yoki 2D/3D bozor uchun Unity (C#) tanlang.",
            "2-qadam: Birinchi oyda katta RPG emas, Tetris yoki Flappy Bird kabi tugallangan mini-o'yin yasang.",
            "3-qadam: O'yin mexanikasi ishlagandan keyingina grafika va ovoz effektlarini qo'shing."
        ],
        "warning": "Birinchi loyihadan katta ochiq dunyo (open-world) o'yinini boshlash tugallanmay qolishiga olib keladi."
    },
    "blockchain_web3": {
        "title": "Blockchain, Web3 va Smart-kontraktlar",
        "steps": [
            "1-qadam: Avval kriptografiya (hash, imzo), bloklar zanjiri va gaz to'lovi (gas fee) mantiqini tushuning.",
            "2-qadam: Solidity tilida oddiy kontrakt yozib, Hardhat/Foundry bilan test tarmog'ida (testnet) sinang.",
            "3-qadam: Xavfsizlik zaifliklari (reentrancy, overflow) ni albatta o'rganing."
        ],
        "warning": "Audit va testlarsiz smart-kontraktni asosiy tarmoqqa (mainnet) chiqarmang."
    },
    "linux_terminal": {
        "title": "Linux va terminal buyruqlari",
        "steps": [
            "1-qadam: `ls`, `cd`, `grep`, `find`, `chmod`, `ps`, `htop` kabi 15 ta asosiy buyruqni yoddan ishlating.",
            "2-qadam: Fayllarni tahrirlash uchun `nano` yoki `vim` asoslarini o'rganing.",
            "3-qadam: Takroriy buyruqlarni `~/.bashrc` ga alias qilib saqlab oling."
        ],
        "warning": "`sudo rm -rf` buyrug'ini yo'lni ikki marta tekshirmasdan aslo ishlatmang."
    },
    "system_design": {
        "title": "Tizim arxitekturasi (System Design)",
        "steps": [
            "1-qadam: Load Balancer, Redis keshlash, CDN va Read Replica tushunchalarini o'rganing.",
            "2-qadam: Og'ir vazifalarni fonga o'tkazish uchun navbat tizimlari (Kafka/RabbitMQ) dan foydalaning.",
            "3-qadam: Har bir arxitektura qarorida tezlik, ishonchlilik va narx muvozanatini hisoblang."
        ],
        "warning": "Kichik loyihani boshidan 20 ta mikroservisga bo'lish ortiqcha murakkablik tug'diradi."
    },
    "seo_traffic": {
        "title": "SEO va bepul organik trafik",
        "steps": [
            "1-qadam: Mijozlar qidiradigan aniq kalit so'zlarni (keywords) topib, foydali maqola/sahifalar yozing.",
            "2-qadam: Sayt tezligini oshiring, mobil moslashuvni va to'g'ri `title`/`meta` teglarni sozlang.",
            "3-qadam: Google Search Console ulab, qaysi sahifalar ko'proq bosilayotganini kuzating."
        ],
        "warning": "Kalit so'zlarni sun'iy ravishda haddan tashqari ko'p yozish Google reytingini tushiradi."
    },
    "copywriting": {
        "title": "Kopirayting va sotuvchi matnlar",
        "steps": [
            "1-qadam: AIDA (Diqqat, Qiziqish, Istak, Harakat) yoki PAS (Muammo, Kuchaytirish, Yechim) formulasini qo'llang.",
            "2-qadam: Mahsulot xususiyatini emas, mijoz oladigan aniq natija va foydani yozing.",
            "3-qadam: Uzun va murakkab gaplarni qisqartirib, o'qishga oson qiling."
        ],
        "warning": "Maqtovli sifatlar ('eng zo'r', 'ajoyib') o'rniga aniq raqam va faktlar yozing."
    },
    "youtube_blogging": {
        "title": "YouTube kanal va video blog",
        "steps": [
            "1-qadam: Video suratga olishdan oldin qiziqarli sarlavha va aniq muqova (thumbnail) g'oyasini o'ylang.",
            "2-qadam: Videoning birinchi 15 soniyasida tomoshabinga nima olishini ko'rsating (kirish so'zini cho'zmang).",
            "3-qadam: Sifatli ovoz (mikrofon) — tasvir sifatidan ham muhimroq ekanini unutmang."
        ],
        "warning": "Birinchi 10 ta videodan keyin natija yo'q deb to'xtab qolmang — tajriba 30+ videodan keyin keladi."
    },
    "podcast_audio": {
        "title": "Podkast va audio kontent",
        "steps": [
            "1-qadam: Yumshoq mebel yoki gilamli xonada (aks-sadosiz) sifatli dinamik mikrofon bilan yozing.",
            "2-qadam: Suhbatdan oldin mehmon uchun 5–7 ta chuqur va noodatiy savol tayyorlang.",
            "3-qadam: Podkastdan eng qiziq 60 soniyali parchalarni Reels/Shorts qilib tarqating."
        ],
        "warning": "Suhbatdoshning gapini bo'lish va tayyorgarliksiz savol berish tinglovchini zeriktiradi."
    },
    "graphic_design": {
        "title": "Grafik dizayn va brending",
        "steps": [
            "1-qadam: Kompozitsiya, ranglar psixologiyasi va tipografika qoidalarini puxta o'rganing.",
            "2-qadam: Logotipni avval qora-oq rangda va kichik o'lchamda o'qiladigan qilib chizing.",
            "3-qadam: Ishlaringizni Behance va Dribbble da chiroyli mockuplarda joylang."
        ],
        "warning": "Bitta dizaynda 4–5 xil shrift va haddan tashqari ko'p effekt ishlatmang."
    },
    "video_editing": {
        "title": "Video montaj va dinamika",
        "steps": [
            "1-qadam: Tomoshabin diqqatini ushlab turish uchun har 3–5 soniyada kadr, rakurs yoki matnni yangilang.",
            "2-qadam: Ovoz darajasini sozlang — fon musiqasi nutqdan pastroq (-18dB atrofida) bo'lsin.",
            "3-qadam: Tez ishlash uchun klaviatura yorliqlarini (shortcuts) o'rganing."
        ],
        "warning": "Har bir kadrga ortiqcha o'tish effekti (transition) qo'yish videoni havaskor ko'rsatadi."
    },
    "photography_light": {
        "title": "Fotografiya va yorug'lik",
        "steps": [
            "1-qadam: Uchdan bir qoidasi (Rule of Thirds) va tabiiy yumshoq yorug'lik (deraza yonida) dan foydalaning.",
            "2-qadam: Ob'yektni orqa fondan ajratish uchun masofa va toza fon tanlang.",
            "3-qadam: Suratga olishdan oldin kamera linzasini artishni odat qiling."
        ],
        "warning": "Kuchli quyosh ostida yoki to'g'ridan-to'g'ri chaqnoq (flash) bilan olish qattiq soyalar hosil qiladi."
    },
    "no_code_tools": {
        "title": "No-Code vositalar (Webflow, Notion, Make)",
        "steps": [
            "1-qadam: Sayt uchun Webflow/Tilda, ma'lumotlar uchun Notion/Airtable tanlang.",
            "2-qadam: Jarayonlarni ulash uchun Make (Integromat) yoki Zapier orqali avtomat zanjir quring.",
            "3-qadam: G'oyani no-code da sinab, daromad keltirgach kerak bo'lsa kodga o'tkazing."
        ],
        "warning": "No-code platformalarning oylik to'lovlari va cheklovlarini boshidan hisobga oling."
    },
    "dropshipping_trade": {
        "title": "Dropshipping va ulgurji savdo",
        "steps": [
            "1-qadam: Tez buzilmaydigan, o'lchami ixcham va muammoni hal qiladigan tovar tanlang.",
            "2-qadam: Kamida 2–3 ta ishonchli yetkazib beruvchi bilan sifat va yetkazish muddatini tekshiring.",
            "3-qadam: Reklama xarajatini (CAC) hisoblab, sof foyda marjasini 30% dan kam qilmang."
        ],
        "warning": "Sifatini o'zingiz ko'rmagan tovarni katta partiyada olib kelish katta tavakkaldir."
    },
    "b2b_sales": {
        "title": "B2B savdo va korporativ mijozlar",
        "steps": [
            "1-qadam: Qaror qabul qiluvchi shaxsni (direktor, marketing rahbari) topib, shaxsiylashtirilgan xat yozing.",
            "2-qadam: Tijorat taklifida kompaniyaning qaysi xarajatini kamaytirish yoki daromadini oshirishni ko'rsating.",
            "3-qadam: Birinchi javob bo'lmasa, muloyimlik bilan 2–3 marta eslatma (follow-up) yuboring."
        ],
        "warning": "Hammaga bir xil shablon PDF yuborish B2B da deyarli ishlamaydi."
    },
    "customer_support": {
        "title": "Mijozlar bilan ishlash va servis",
        "steps": [
            "1-qadam: Norozi mijozni bo'lmasdan eshiting va muammoni tushunganingizni bildiring.",
            "2-qadam: Aybdor qidirish o'rniga tez va aniq yechim (yoki kompensatsiya) taklif qiling.",
            "3-qadam: Tez-tez so'raladigan savollar uchun aniq javoblar bazasi (FAQ) yarating."
        ],
        "warning": "Mijoz bilan tortishish sizni haq qilsa ham, mijozni yo'qotishga olib keladi."
    },
    "hr_hiring": {
        "title": "Xodim tanlash (HR) va ishga olish",
        "steps": [
            "1-qadam: Vakansiya ochishdan oldin xodim birinchi 90 kunda qanday natija berishi kerakligini yozing.",
            "2-qadam: Nazariy savollar o'rniga kichik amaliy topshiriq va o'tgan tajribadagi real holatlarni so'rang.",
            "3-qadam: Ko'nikmadan tashqari, jamoa qadriyatlariga mosligini (culture fit) baholang."
        ],
        "warning": "Shoshilib ishga olish va kechikib bo'shatish jamoa samaradorligini pasaytiradi."
    },
    "product_management": {
        "title": "Product Management va Roadmap",
        "steps": [
            "1-qadam: Funksiyalarni RICE yoki ICE usuli (Ta'sir, Ishonch, Sarf) bilan saralang.",
            "2-qadam: Foydalanuvchilar bilan muntazam intervyu o'tkazib, ularning xulq-atvorini tahlil qiling.",
            "3-qadam: Har bir yangi funksiya uchun aniq muvaffaqiyat ko'rsatkichi (KPI/metric) belgilang."
        ],
        "warning": "Raqobatchining har bir funksiyasini ko'r-ko'rona ko'chirish mahsulotni murakkablashtiradi."
    },
    "project_agile": {
        "title": "Agile, Scrum va loyiha boshqaruvi",
        "steps": [
            "1-qadam: Ishlarni 1–2 haftalik sprintlarga bo'ling va Trello/Jira da holatini kuzating.",
            "2-qadam: Har kuni 15 daqiqalik qisqa stand-up uchrashuvda to'siqlarni aniqlang.",
            "3-qadam: Har sprint oxirida retrospektiva qilib, jarayonni yaxshilang."
        ],
        "warning": "Jarayon va hisobotlarga berilib ketib, real mahsulot chiqarishni sekinlashtirmang."
    },
    "remote_work": {
        "title": "Masofaviy ish (Remote Work)",
        "steps": [
            "1-qadam: Xalqaro platformalar (WeWorkRemotely, RemoteOK, LinkedIn) uchun inglizcha CV va portfolio tayyorlang.",
            "2-qadam: Uyda alohida ish burchagi va aniq ish soatlari belgilang.",
            "3-qadam: Masofaviy jamoada yozma muloqotni aniq va o'z vaqtida olib boring."
        ],
        "warning": "Ish va dam olish vaqtini ajratmaslik uyda tez charchashga olib keladi."
    },
    "linkedin_networking": {
        "title": "LinkedIn va professional netvorking",
        "steps": [
            "1-qadam: Profil sarlavhasiga (headline) kasbingiz va asosiy ko'nikmangizni kalit so'zlar bilan yozing.",
            "2-qadam: Haftada 1–2 marta o'rgangan tajribangiz yoki loyihangiz haqida post joylang.",
            "3-qadam: Soha mutaxassislariga samimiy va qisqa xabar bilan ulaning."
        ],
        "warning": "Bo'sh profil bilan faqat 'ish bering' deb xabar yozish natija bermaydi."
    },
    "portfolio_github": {
        "title": "Kuchli IT portfolio va GitHub",
        "steps": [
            "1-qadam: 3 ta real muammoni hal qiladigan to'liq loyihani jonli demo havolasi bilan joylang.",
            "2-qadam: Har bir repozitoriyga skrinshot, arxitektura va ishga tushirish yo'riqnomasi (README) yozing.",
            "3-qadam: GitHub profil sahifangizni (profile README) chiroyli qilib bezang."
        ],
        "warning": "Boshqalardan ko'chirilgan oddiy kalkulyator yoki to-do listlar ish beruvchini qiziqtirmaydi."
    },
    "hackathon_prep": {
        "title": "Hakatonlarda g'olib bo'lish",
        "steps": [
            "1-qadam: Jamoani oldindan yig'ing (1 dizayner, 1 frontend, 1 backend/AI, 1 taqdimotchi).",
            "2-qadam: Barcha vaqtni kodga sarflamang — oxirgi 4 soatni demo video va pitch deck ga ajrating.",
            "3-qadam: Hakamlarga ishlaydigan bitta aniq ssenariyni jonli ko'rsating."
        ],
        "warning": "Hakatonda haddan tashqari katta tizim quraman deb yarim tayyor loyiha bilan chiqmang."
    },
    "grant_scholarship": {
        "title": "Xalqaro grantlar va stipendiyalar",
        "steps": [
            "1-qadam: Hujjat topshirishdan 6 oy oldin til sertifikati (IELTS/TOEFL) va baholarni tayyorlang.",
            "2-qadam: Motivatsion xatda umumiy gaplar emas, aniq yutuqlaringiz va kelajak rejangizni yozing.",
            "3-qadam: Bir nechta dasturga (DAAD, Chevening, Erasmus, El-yurt umidi) parallel topshiring."
        ],
        "warning": "Deadline ga 2 kun qolganda shoshilib yozilgan ariza deyarli hech qachon o'tmaydi."
    },
    "study_abroad": {
        "title": "Chet elda o'qish va universitet tanlash",
        "steps": [
            "1-qadam: Maqsadingizga mos 5–8 ta universitetni (xavfsiz, o'rta, top) ro'yxat qiling.",
            "2-qadam: Viza talablari, yashash xarajatlari va ishlash ruxsatini oldindan tekshiring.",
            "3-qadam: Hujjatlarni tarjima va notarial tasdiqlashni oldindan bitiring."
        ],
        "warning": "Faqat reytingiga qarab moliyaviy imkoniyatingizga to'g'ri kelmaydigan shaharni tanlamang."
    },
    "sat_gmat_prep": {
        "title": "SAT, GMAT va xalqaro testlar",
        "steps": [
            "1-qadam: Rasmiy Bluebook yoki rasmiy qo'llanmalardagi sinov testidan boshlang.",
            "2-qadam: Matematika bo'limidagi barcha mavzularni tez va xatosiz ishlashga odatlaning.",
            "3-qadam: Qiyin savollarda to'xtab qolmay, vaqtni qat'iy nazorat qiling."
        ],
        "warning": "Norasmiy va sifatsiz test to'plamlari bilan tayyorlanish chalg'itadi."
    },
    "arabic_russian_lang": {
        "title": "Chet tillarini (Rus, Arab va b.) o'rganish",
        "steps": [
            "1-qadam: Avval eng ko'p ishlatiladigan 500 ta so'z va kundalik iboralarni o'rganing.",
            "2-qadam: Ona tilida so'zlashuvchilar (native speakers) bilan qisqa dialoglar qiling.",
            "3-qadam: Har kuni 20 daqiqa tinglab, talaffuzni taqlid qiling."
        ],
        "warning": "Xato gapirishdan uyalish til o'rganishdagi eng katta to'siqdir."
    },
    "speed_reading": {
        "title": "Tez o'qish va diqqat",
        "steps": [
            "1-qadam: Matnni ichda ovoz chiqarib o'qishni (subvokalizatsiya) kamaytiring.",
            "2-qadam: Qalam yoki barmoq bilan qator bo'ylab ko'z harakatini tezlashtiring.",
            "3-qadam: Avval sarlavha va xulosalarni ko'zdan kechirib, keyin asosiy qismni o'qing."
        ],
        "warning": "Tushunmasdan faqat ko'z yugurtirish o'qish samarasini yo'qotadi."
    },
    "memory_mnemonics": {
        "title": "Xotirani kuchaytirish va mnemonika",
        "steps": [
            "1-qadam: Oraliq takrorlash (Spaced Repetition — Anki) usulidan foydalaning.",
            "2-qadam: Quruq ma'lumotlarni yorqin tasvirlar yoki hikoyalar bilan bog'lang (mnemonika).",
            "3-qadam: Yangi ma'lumotni o'rgangandan keyin boshqa birovga tushuntirib bering."
        ],
        "warning": "Uyqusizlik xotira ma'lumotlarini qisqa muddatdan uzoq muddatga o'tkazishni buzadi."
    },
    "critical_thinking": {
        "title": "Tanqidiy fikrlash va tahlil",
        "steps": [
            "1-qadam: Har bir xabar yoki fikrda 'Manbasi kim va buning ortida qanday manfaat bor?' deb so'rang.",
            "2-qadam: Faktlarni hissiyotlardan va shaxsiy fikrlardan ajratib oling.",
            "3-qadam: Qaror chiqarishdan oldin qarama-qarshi dalillarni ham o'rganing."
        ],
        "warning": "Faqat bitta manba yoki sarlavhaga qarab xulosa chiqarish xatolarga olib keladi."
    },
    "emotional_iq": {
        "title": "Emotsional intellekt (EQ)",
        "steps": [
            "1-qadam: G'azab yoki hayajon paytida javob berishdan oldin 10 soniya chuqur nafas oling.",
            "2-qadam: Boshqa odamning xatti-harakatini baholashdan oldin uning holatiga kirib ko'ring.",
            "3-qadam: Hissiyotlaringizni yashirmay, ularni xotirjam va madaniyatli ifodalang."
        ],
        "warning": "Jahl ustida aytilgan so'z va yozilgan xabarlarni keyin qaytarib bo'lmaydi."
    },
    "conflict_resolution": {
        "title": "Nizolarni konstruktiv hal qilish",
        "steps": [
            "1-qadam: 'Sen aybdorsan' o'rniga 'Men bu vaziyatda shunday his qilyapman' shaklida gapiring.",
            "2-qadam: Tortishuvda g'olib bo'lishni emas, umumiy muammoni hal qilishni maqsad qiling.",
            "3-qadam: Ikkala tomon uchun ham maqbul bo'lgan o'rtacha yechim (kompromiss) izlang."
        ],
        "warning": "O'tgan eski xatolarni eslab bahslashish muammoni yanada kattalashtiradi."
    },
    "confidence_mindset": {
        "title": "O'ziga ishonch va qo'rquvni yengish",
        "steps": [
            "1-qadam: Ishonch o'tirib o'ylashdan emas, kichik qiyinchiliklarni amalda yengishdan tug'iladi.",
            "2-qadam: O'zingizni boshqalarning 10-yillik natijasi bilan emas, kechagi o'zingiz bilan solishtiring.",
            "3-qadam: Erishgan kichik yutuqlaringizni alohida daftarga yozib boring."
        ],
        "warning": "Mukammal bo'lishni kutish sizni umuman boshlamaslikka olib keladi."
    },
    "habit_building": {
        "title": "Odatlar shakllantirish (Atomic Habits)",
        "steps": [
            "1-qadam: Yangi odatni atigi 2 daqiqalik kichik harakatdan boshlang (masalan, 1 bet o'qish).",
            "2-qadam: Uni mavjud odatga bog'lang ('Ertalab choy ichgach, 10 daqiqa kitob o'qiyman').",
            "3-qadam: Yomon odat uchun to'siq yarating (telefonni uzoqroqqa qo'ying)."
        ],
        "warning": "Bir kunda hamma odatni birdan o'zgartirishga urinish tezda tashlab ketishga sabab bo'ladi."
    },
    "dopamine_detox": {
        "title": "Dopamin detoksi va ekran vaqti",
        "steps": [
            "1-qadam: Telefonda qisqa video ilovalar uchun kunlik vaqt chegarasi (masalan, 20 daqiqa) qo'ying.",
            "2-qadam: Ertalab uyg'ongandan keyin birinchi 30 daqiqa telefonni qo'lga olmang.",
            "3-qadam: Zerikishni telefon bilan emas, yurish, suhbat yoki kitob bilan to'ldiring."
        ],
        "warning": "Qisqa videolar miyaning chuqur fikrlash va sabr qilish qobiliyatini pasaytiradi."
    },
    "morning_routine": {
        "title": "Samarali ertalabki kun tartibi",
        "steps": [
            "1-qadam: Uyg'ongach bir stakan iliq suv iching va 10 daqiqa quyosh nuri ostida yuring.",
            "2-qadam: 10–15 daqiqa yengil badantarbiya qilib qon aylanishini yaxshilang.",
            "3-qadam: Yangiliklar o'qishdan oldin kunning eng muhim 1 ta vazifasini bajaring."
        ],
        "warning": "Budilnikni 5 marta kechiktirish (snooze) ertalabki charchoqni yanada kuchaytiradi."
    },
    "sleep_quality": {
        "title": "Sifatli uyqu va tiklanish",
        "steps": [
            "1-qadam: Xonani salqin (18–20°C) va to'liq qorong'i qiling.",
            "2-qadam: Kunning ikkinchi yarmida (soat 15:00 dan keyin) kofe va achchiq choy ichmang.",
            "3-qadam: Dam olish kunlari ham uxlash va uyg'onish vaqtini 1 soatdan ko'p o'zgartirmang."
        ],
        "warning": "Yotoqda telefon ko'rish miyaga 'hali kunduzi' degan signal berib uyquni qochiradi."
    },
    "fitness_gym": {
        "title": "Sport zali va kuch mashqlari",
        "steps": [
            "1-qadam: Haftada 3–4 marta bazaviy mashqlarni (squat, push-up, pull-up, deadlift) to'g'ri texnika bilan bajaring.",
            "2-qadam: Og'irlikni birdan emas, har hafta oz-ozdan oshirib boring (progressive overload).",
            "3-qadam: Mushaklar mashq paytida emas, uyqu va dam olishda o'sishini unutmang."
        ],
        "warning": "Qizish (warm-up) qilmasdan katta og'irlik ko'tarish jarohatga olib keladi."
    },
    "home_workout": {
        "title": "Uyda anjomlarsiz mashq qilish",
        "steps": [
            "1-qadam: 20 daqiqalik doiraviy mashq qiling: otjimaniya, cho'nqayish (squat), plank va press.",
            "2-qadam: Mashqlarni kunning aniq bir vaqtiga belgilab, kiyimingizni oldindan tayyorlang.",
            "3-qadam: Har hafta takrorlar sonini 1–2 taga oshirib boring."
        ],
        "warning": "Haftada bir marta haddan tashqari charchab qolguncha shug'ullangandan, muntazam 20 daqiqa afzal."
    },
    "posture_ergonomics": {
        "title": "To'g'ri o'tirish va ergonomika",
        "steps": [
            "1-qadam: Monitorning yuqori qismi ko'z balandligida bo'lsin — bo'yinni pastga egmang.",
            "2-qadam: Oyoqlar polga to'liq tegib tursin, bel qismida tayanch (yostiqcha) bo'lsin.",
            "3-qadam: Har 50 daqiqada 5 daqiqa turib yelka va belni cho'zish mashqlarini qiling."
        ],
        "warning": "Noutbukda soatlab egilib ishlash umurtqa va bo'yin og'rig'iga olib keladi."
    },
    "eye_care_screen": {
        "title": "Ko'zni asrash (20-20-20 qoidasi)",
        "steps": [
            "1-qadam: 20-20-20 qoidasi — har 20 daqiqada 20 fut (6 metr) uzoqlikka 20 soniya qarang.",
            "2-qadam: Xona yorug'ligi bilan ekran yorug'ligini moslang (qorong'ida yorqin ekranga qaramang).",
            "3-qadam: Tez-tez ko'z pirpirating va kerak bo'lsa shifokor tavsiyasi bilan namlovchi tomchi ishlating."
        ],
        "warning": "Qorong'i xonada telefon yoki monitorni uzoq tikilish ko'rish qobiliyatini tez charchatadi."
    },
    "freelance_taxes": {
        "title": "Frilans, soliq va rasmiy faoliyat",
        "steps": [
            "1-qadam: O'zini o'zi band qilgan shaxs yoki YaTT sifatida ro'yxatdan o'tib rasmiy ishlang.",
            "2-qadam: Har bir daromaddan soliq va majburiy to'lovlar uchun alohida hisobda ulush ajratib boring.",
            "3-qadam: Yirik loyihalar uchun invoys va dalolatnoma (akt) yuritishni odat qiling."
        ],
        "warning": "Katta tushumlarni rasmiylashtirmasdan yuritish keyinchalik jarimalarga sabab bo'lishi mumkin."
    },
    "passive_income": {
        "title": "Passiv daromad manbalari",
        "steps": [
            "1-qadam: Bir marta yaratilib ko'p marta sotiladigan mahsulot (shablon, elektron kitob, mini-kurs, plugin) yarating.",
            "2-qadam: Avval faol daromad orqali bozor talabini o'rganing, keyin tizimlashtiring.",
            "3-qadam: Mahsulotni yangilab va avtomatik sotuv voronkasiga ulab boring."
        ],
        "warning": "'Hech narsa qilmasdan darhol boyib ketish' va'dalari har doim firibgarlikdir."
    },
    "crypto_risks": {
        "title": "Kripto xavfsizligi va risk boshqaruvi",
        "steps": [
            "1-qadam: Asosiy mablag'ni birjada emas, shaxsiy sovuq hamyonda (hardware/cold wallet) saqlang.",
            "2-qadam: Seed-ibora (12/24 ta so'z) ni hech qachon rasmga olmang va internetga saqlamang.",
            "3-qadam: Faqat yo'qotishga tayyor bo'lgan mablag' bilan ishlang, qarzga olmang."
        ],
        "warning": "Noma'lum havolalarga hamyonni ulash (drain) barcha mablag'ni bir soniyada yo'qotadi."
    },
    "real_estate_buy": {
        "title": "Ko'chmas mulk sotib olish",
        "steps": [
            "1-qadam: Joylashuv, transport, maktab va kelajakdagi infratuzilmani o'rganing.",
            "2-qadam: Kadastr hujjatlari, taqiq/garov yo'qligi va quruvchining avvalgi loyihalarini tekshiring.",
            "3-qadam: Ijara daromadi uchun olsangiz, yillik sof daromad (ROI) ni hisoblang."
        ],
        "warning": "Hujjati to'liq bo'lmagan yoki ruxsatsiz qurilayotgan ob'ektlarga pul tikmang."
    },
    "car_buying": {
        "title": "Avtomobil tanlash va tekshirish",
        "steps": [
            "1-qadam: Mashinani olishdan oldin mustaqil ustaxonada dvigatel, korobka va kuzovni tekshirtiring.",
            "2-qadam: Probeg, bo'yalgan qismlar va jarimalar tarixini tekshiring.",
            "3-qadam: Xarid byudjetining 10% ini birinchi texnik xizmat (moy, shina, sug'urta) uchun qoldiring."
        ],
        "warning": "Faqat tashqi ko'rinishi yaltiroq ekaniga qarab texnik tekshiruvsiz mashina olmang."
    },
    "family_budget": {
        "title": "Oilaviy byudjetni rejalashtirish",
        "steps": [
            "1-qadam: Oy boshida oilaning barcha doimiy xarajatlari (kommunal, oziq-ovqat, ta'lim) ro'yxatini tuzing.",
            "2-qadam: Yirik xaridlar uchun alohida jamg'arma fondini birgalikda yig'ing.",
            "3-qadam: Oy oxirida xarajatlar bo'yicha ochiq va xotirjam tahlil qiling."
        ],
        "warning": "Yirik moliyaviy qarorlarni juftingiz bilan maslahatlashmasdan qabul qilmang."
    },
    "minimalism_declutter": {
        "title": "Minimalizm va soddalik",
        "steps": [
            "1-qadam: Oxirgi 1 yilda ishlatilmagan kiyim va buyumlarni saralab, ehson qiling yoki soting.",
            "2-qadam: Yangi narsa sotib olishdan oldin '1 kirdi — 1 chiqdi' qoidasiga amal qiling.",
            "3-qadam: Raqamli tartib: keraksiz obunalar, fayllar va xabarnomalarni o'chiring."
        ],
        "warning": "Sifatli bitta buyum o'rniga arzon va keraksiz ko'p narsa yig'ish joy ham, fikrni ham band qiladi."
    },
    "home_organization": {
        "title": "Uy va ish joyini tartiblash",
        "steps": [
            "1-qadam: Har bir buyumning aniq o'z joyi bo'lsin — ishlatgandan keyin o'sha joyga qaytaring.",
            "2-qadam: Kechqurun uxlashdan oldin 10 daqiqa 'tez yig'ishtirish' (10-minute reset) qiling.",
            "3-qadam: Ish stolida faqat hozir ishlayotgan narsalaringiz tursin."
        ],
        "warning": "Tartibsiz ish stoli ko'z orqali miyani charchatadi va diqqatni bo'ladi."
    },
    "cooking_quick": {
        "title": "Tez va foydali taom tayyorlash",
        "steps": [
            "1-qadam: Yakshanba kuni 3–4 kunlik asosiy masalliqlarni (guruch, tovuq, sabzavot) tayyorlab qo'ying.",
            "2-qadam: 20 daqiqada pishadigan 5 ta sevimli sog'lom retseptingiz ro'yxatini tuzing.",
            "3-qadam: Do'konga och qoringa emas, aniq ro'yxat bilan boring."
        ],
        "warning": "Har kuni fast-fud buyurtma qilish ham cho'ntakka, ham sog'liqqa zarar yetkazadi."
    },
    "coffee_energy": {
        "title": "Kofein va tabiiy energiya",
        "steps": [
            "1-qadam: Ertalabki kofeni uyg'ongandan 60–90 daqiqa o'tgach iching — shunda tushdan keyingi charchoq kamayadi.",
            "2-qadam: Kuniga 1–2 finjondan oshirmang va yonida albatta suv iching.",
            "3-qadam: Tushlikdan keyin 10 daqiqa yurish kofedan ko'ra yaxshiroq tetiklashtiradi."
        ],
        "warning": "Energetik ichimliklar yurak va asab tizimini tezda holdan toydiradi."
    },
    "parenting_kids": {
        "title": "Farzand tarbiyasi va muloqot",
        "steps": [
            "1-qadam: Bolaga nasihat qilishdan ko'ra, o'zingiz namuna ko'rsating — bolalar so'zni emas, harakatni ko'chiradi.",
            "2-qadam: Har kuni telefonsiz kamida 20 daqiqa bolaning qiziqishlari haqida suhbatlashing.",
            "3-qadam: Natijani emas, bolaning harakati va tirishqoqligini maqtang."
        ],
        "warning": "Bolani boshqa bolalar bilan solishtirish uning o'ziga bo'lgan ishonchini sindiradi."
    },
    "marriage_relationship": {
        "title": "Oila va munosabatlarda uyg'unlik",
        "steps": [
            "1-qadam: Muammolarni yig'ib qo'ymay, o'z vaqtida hurmat va mehr bilan muhokama qiling.",
            "2-qadam: Haftada bir marta ikkovingiz uchun alohida vaqt (suhbat, sayr) ajrating.",
            "3-qadam: Kichik yaxshiliklar uchun rahmat aytishni unutmang."
        ],
        "warning": "Jim turib xafa bo'lish va 'o'zi tushunishi kerak' deb kutish tushunmovchilikni oshiradi."
    },
    "friendship_social": {
        "title": "Do'stlar orttirish va sifatli davra",
        "steps": [
            "1-qadam: O'zingiz qiziqqan klublar (kitob, sport, IT hamjamiyat, til kurslari) ga qatnashing.",
            "2-qadam: Suhbatda o'zingiz haqingizda ko'p gapirishdan ko'ra, samimiy qiziqish bilan tinglang.",
            "3-qadam: Sizni rivojlanishga undaydigan ijobiy insonlar bilan aloqani mustahkamlang."
        ],
        "warning": "G'iybat va shikoyatga to'la davrada uzoq qolish energiyangizni so'rib oladi."
    },
    "charity_volunteering": {
        "title": "Volontyorlik va jamiyatga foyda",
        "steps": [
            "1-qadam: O'zingiz yaxshi biladigan soha (ta'lim, IT, ekologiya) bo'yicha bepul yordam bering.",
            "2-qadam: Mahalliy tashabbuslar yoki yoshlarga mentorlik qilishdan boshlang.",
            "3-qadam: Yordamni muntazam va tizimli (masalan, oyda 1 kun) rejalashtiring."
        ],
        "warning": "O'z resurs va vaqtingizni hisobga olmay haddan ortiq majburiyat olmang."
    },
    "eco_sustainability": {
        "title": "Ekologiya va resurslarni tejash",
        "steps": [
            "1-qadam: Bir martalik plastik paketlar o'rniga matoli sumka va ko'p martalik suv idishi ishlating.",
            "2-qadam: Chiqindilarni (qog'oz, plastik, batareya) iloji boricha saralab topshiring.",
            "3-qadam: Suv va elektr energiyasidan tejamkor foydalanishni odat qiling."
        ],
        "warning": "Hamma narsani birdan ideal qilish shart emas — kichik kundalik odatlar katta ta'sir qiladi."
    },
    "legal_contracts": {
        "title": "Shartnoma va huquqiy ehtiyotkorlik",
        "steps": [
            "1-qadam: Imzo chekishdan oldin to'lov muddati, jarimalar va bekor qilish shartlarini to'liq o'qing.",
            "2-qadam: Barcha og'zaki kelishuvlarni (muddat, hajm, narx) shartnomaga yozma kiriting.",
            "3-qadam: Katta summa yoki uzoq muddatli shartnomalarni yuristga ko'rsating."
        ],
        "warning": "'Keyin kelishib olamiz' deb bo'sh yoki noaniq shartnomaga imzo qo'ymang."
    },
    "insurance_safety": {
        "title": "Sug'urta va favqulodda tayyorgarlik",
        "steps": [
            "1-qadam: Sayohat, mashina va sog'liq uchun mos sug'urta polislarini solishtirib tanlang.",
            "2-qadam: Uyda birinchi yordam qutisi, muhim hujjatlar nusxasi va favqulodda aloqa raqamlarini saqlang.",
            "3-qadam: Sug'urta shartnomalaridagi istisno holatlar (nimalar qoplanmasligi) ni o'qing."
        ],
        "warning": "Eng arzon sug'urtani shartlarini o'qimasdan olish kerakli paytda foyda bermasligi mumkin."
    },
    "music_instrument": {
        "title": "Musiqa asbobini o'rganish",
        "steps": [
            "1-qadam: Haftada 1 marta 2 soat emas, har kuni 15–20 daqiqa muntazam mashq qiling.",
            "2-qadam: Qiyin kuyni sekin tempda (metronom bilan) xatosiz chalib, keyin tezlashtiring.",
            "3-qadam: O'zingiz yoqtirgan oddiy kuylarni chalishdan boshlab zavq oling."
        ],
        "warning": "Barmoqlar va qo'l holatini boshidan noto'g'ri qo'yish keyinchalik tezlikni cheklaydi."
    },
    "chess_strategy": {
        "title": "Shaxmat va strategik fikrlash",
        "steps": [
            "1-qadam: Har kuni 15 daqiqa taktik masalalar (puzzles) yechib, kombinatsiyalarni ko'rishni o'rganing.",
            "2-qadam: Debyutlarni yodlashdan oldin markazni egallash, figuralarni rivojlantirish va shohni himoyalashni o'zlashtiring.",
            "3-qadam: Har bir o'yindan keyin xatolaringizni tahlil qiling (yutganingizni ham)."
        ],
        "warning": "Faqat 1 daqiqalik (bullet) o'yinlar o'ynash chuqur fikrlashni rivojlantirmaydi."
    },
    "life_purpose": {
        "title": "Hayotiy maqsad va uzoq muddatli vizyon",
        "steps": [
            "1-qadam: Ikigai modelini qo'llang: nimani yaxshi ko'rasiz, nimada kuchlisiz, odamlarga nima kerak va nima daromad keltiradi?",
            "2-qadam: 5 yildan keyin qanday kun kechirishni xohlashingizni batafsil yozib chiqing.",
            "3-qadam: Katta maqsadni shu haftadagi bitta kichik amaliy qadamga aylantiring."
        ],
        "warning": "Hayotiy maqsadni uyda o'ylab topishga urinmang — u harakat va tajribalar ichida oydinlashadi."
    }
}

CONTEXT_ANGLES: list[tuple[str, list[str], str]] = [
    [
        "umumiy",
        [
            "umumiy",
            "asosiy",
            "general"
        ],
        "Asosiy amaliy yondashuv: kichik qadamdan boshlab har kuni muntazam bajaring."
    ],
    [
        "boshlangich",
        [
            "boshlang'ich",
            "noldan",
            "yangi",
            "beginner"
        ],
        "Noldan boshlovchilar uchun: avval poydevorni mustahkamlab, murakkab qismlarga shoshilmang."
    ],
    [
        "orta_daraja",
        [
            "o'rta daraja",
            "intermediate",
            "rivojlantirish"
        ],
        "O'rta daraja uchun: nazariyani kamaytirib, real muammolar va tezlik ustida ishlang."
    ],
    [
        "professional",
        [
            "senior",
            "professional",
            "chuqur",
            "advanced"
        ],
        "Professional daraja uchun: tizimlilik, sifat nazorati va o'lchanadigan natijaga e'tibor bering."
    ],
    [
        "talaba_uchun",
        [
            "talaba",
            "universitet",
            "student",
            "o'quvchi"
        ],
        "Talabalar uchun: darsdan tashqari kuniga 1 soat amaliyot va bepul kampus/online resurslardan foydalaning."
    ],
    [
        "maktab_uchun",
        [
            "maktab",
            "o'smir",
            "yoshlar",
            "school"
        ],
        "O'quvchilar uchun: o'yin va qiziqish orqali o'rganing, kunlik 30 daqiqa yetarli."
    ],
    [
        "ishlaydiganlar",
        [
            "ishdan keyin",
            "band",
            "kechqurun",
            "busy"
        ],
        "Band odamlar uchun: ertalabki 45 daqiqalik sokin vaqtni shu maqsadga ajrating."
    ],
    [
        "byudjetsiz",
        [
            "tekin",
            "bepul",
            "pulsiz",
            "byudjetsiz",
            "free"
        ],
        "Byudjetsiz yo'l: ochiq manbali (open-source) darslar, YouTube va bepul hamjamiyatlardan foydalaning."
    ],
    [
        "kam_byudjet",
        [
            "arzon",
            "kichik pul",
            "kam xarajat",
            "low budget"
        ],
        "Kam byudjet bilan: faqat eng zarur vositalarga pul sarflang, qolganini qo'lda sinang."
    ],
    [
        "katta_byudjet",
        [
            "sarmoya",
            "investitsiya",
            "kengaytirish",
            "scale"
        ],
        "Katta byudjet bilan: jarayonni tezlashtirish uchun tajribali mutaxassis va sifatli vosita yollang."
    ],
    [
        "tezkor_start",
        [
            "tez",
            "shoshilinch",
            "bir hafta",
            "fast"
        ],
        "Tezkor natija uchun: 80/20 qoidasi bilan faqat eng katta ta'sir beradigan 20% ishni bajaring."
    ],
    [
        "uzoq_muddat",
        [
            "barqaror",
            "uzoq muddat",
            "yillar",
            "long term"
        ],
        "Uzoq muddatli reja: shoshilmasdan har hafta kichik, lekin to'xtamaydigan odat quring."
    ],
    [
        "yakka_holda",
        [
            "o'zim",
            "yakka",
            "solo",
            "mustaqil"
        ],
        "Yakka ishlashda: avtomatlashtirish va tayyor shablonlardan foydalanib vaqtingizni tejang."
    ],
    [
        "jamoa_bilan",
        [
            "jamoa",
            "sherik",
            "team",
            "guruh"
        ],
        "Jamoa bilan: rollarni aniq taqsimlab, haftalik qisqa hisobot uchrashuvini yo'lga qo'ying."
    ],
    [
        "masofaviy",
        [
            "uydan",
            "remote",
            "masofaviy",
            "online"
        ],
        "Masofaviy formatda: yozma kelishuv, aniq muddat va tartibli ish joyini ta'minlang."
    ],
    [
        "oflayn_uchrashuv",
        [
            "oflayn",
            "ofis",
            "jonli",
            "offline"
        ],
        "Oflayn formatda: jonli muloqot va mahalliy tadbirlardan maksimal foyda oling."
    ],
    [
        "mahalliy_bozor",
        [
            "o'zbekiston",
            "toshkent",
            "mahalliy",
            "local"
        ],
        "Mahalliy bozor uchun: o'zbek tilidagi sifatli kontent va mahalliy to'lov tizimlariga moslashing."
    ],
    [
        "xalqaro_bozor",
        [
            "xalqaro",
            "chet el",
            "global",
            "usa",
            "europe"
        ],
        "Xalqaro bozor uchun: ingliz tilidagi standartlar, global sifat va xalqaro to'lovlarga tayyorlaning."
    ],
    [
        "ai_yordamida",
        [
            "ai bilan",
            "chatgpt",
            "gemini",
            "sun'iy intellekt"
        ],
        "AI yordamida: Gemini/ChatGPT dan g'oya, tahlil va qoralama tayyorlashda ikkinchi miya sifatida foydalaning."
    ],
    [
        "avtomatlashtirish",
        [
            "avtomat",
            "skript",
            "bot",
            "automation"
        ],
        "Avtomatlashtirish: takroriy qadamlarni skript, shablon yoki botlarga topshiring."
    ],
    [
        "xavfsizlik_himoya",
        [
            "xavfsiz",
            "himoya",
            "risk",
            "safety"
        ],
        "Xavfsizlik nuqtai nazaridan: zaxira nusxa (backup) va ikki bosqichli himoyani birinchi o'ringa qo'ying."
    ],
    [
        "sifat_nazorati",
        [
            "sifat",
            "tekshiruv",
            "audit",
            "quality"
        ],
        "Sifat nazorati: har bir bosqich oxirida checklist asosida tekshiruv o'tkazing."
    ],
    [
        "vaqt_tejash",
        [
            "vaqt",
            "samaradorlik",
            "tezroq",
            "time"
        ],
        "Vaqtni tejash: tayyor kutubxona, klaviatura yorliqlari va shablonlardan foydalaning."
    ],
    [
        "pul_ishlash",
        [
            "daromad",
            "pul topish",
            "monetizatsiya",
            "income"
        ],
        "Daromadga chiqish: birinchi navbatda real mijoz muammosini yechib, qiymat evaziga haq oling."
    ],
    [
        "tejamkorlik",
        [
            "tejash",
            "xarajat",
            "ekonom",
            "save"
        ],
        "Tejamkorlik: bepul muqobillarni solishtirib, yashirin oylik obunalarni tekshiring."
    ],
    [
        "portfolio_uchun",
        [
            "portfolio",
            "namuna",
            "case study",
            "showcase"
        ],
        "Portfolio uchun: jarayon, muammo va aniq o'lchanadigan natijani skrinshotlar bilan ko'rsating."
    ],
    [
        "intervyu_uchun",
        [
            "suhbat",
            "interview",
            "ishga kirish",
            "savol"
        ],
        "Suhbatga tayyorlanishda: nazariyadan tashqari real loyihadagi qiyin vaziyatni qanday yechganingizni ayting."
    ],
    [
        "imtihon_uchun",
        [
            "imtihon",
            "test",
            "sinov",
            "exam"
        ],
        "Imtihon oldidan: vaqtni o'lchab sinov testlarini ishlang va xatolar ustida ishlang."
    ],
    [
        "ertalabki_reja",
        [
            "ertalab",
            "tongda",
            "morning"
        ],
        "Ertalabki reja: miya eng tiniq paytda — tongda eng qiyin vazifani bajaring."
    ],
    [
        "kechki_reja",
        [
            "kechqurun",
            "tunda",
            "evening"
        ],
        "Kechqurun: yangi og'ir mavzu o'rniga takrorlash, rejalashtirish va yengil tahlil qiling."
    ],
    [
        "dam_olish_kuni",
        [
            "shanba",
            "yakshanba",
            "weekend"
        ],
        "Dam olish kunlari: haftalik natijalarni sarhisob qilib, keyingi haftani rejalashtiring."
    ],
    [
        "birinchi_oy",
        [
            "30 kun",
            "birinchi oy",
            "first month"
        ],
        "Birinchi 30 kun rejasi: har kuni kichik, uzluksiz harakat bilan odat shakllantiring."
    ],
    [
        "uch_oylik_reja",
        [
            "90 kun",
            "3 oy",
            "quarter"
        ],
        "90 kunlik reja: har 30 kunda o'z natijangizni o'lchab, strategiyani moslashtiring."
    ],
    [
        "bir_yillik_reja",
        [
            "1 yil",
            "yillik",
            "annual"
        ],
        "1 yillik maqsad: katta marrani choraklarga va haftalik aniq vazifalarga bo'ling."
    ],
    [
        "xatolarni_tuzatish",
        [
            "xato",
            "muammo",
            "tuzatish",
            "fix"
        ],
        "Xatolarni tuzatishda: simptomni emas, muammoning asosiy sababini (root cause) toping."
    ],
    [
        "tahlil_statistika",
        [
            "tahlil",
            "raqam",
            "statistika",
            "analytics"
        ],
        "Tahlil va raqamlar: taxminlarga emas, o'lchanadigan ko'rsatkichlar (KPI) ga tayaning."
    ],
    [
        "ijodiy_yondashuv",
        [
            "kreativ",
            "noodatiy",
            "ijodiy",
            "creative"
        ],
        "Ijodiy yondashuv: odatiy qolipdan chiqib, ikkita boshqa soha g'oyasini birlashtirib ko'ring."
    ],
    [
        "minimalist_usul",
        [
            "sodda",
            "minimal",
            "oddiy",
            "simple"
        ],
        "Minimalist usul: ortiqcha murakkablikni olib tashlab, eng muhim bitta narsaga diqqat qiling."
    ],
    [
        "mobil_telefon",
        [
            "telefon",
            "mobil",
            "smartphone",
            "app"
        ],
        "Telefon orqali: maxsus mobil ilovalar va audio darslardan yo'lda ham foydalaning."
    ],
    [
        "kompyuter_uchun",
        [
            "kompyuter",
            "noutbuk",
            "desktop",
            "pc"
        ],
        "Kompyuterda: ikki oynali ish tartibi va chalg'ituvchi saytlarni bloklashdan foydalaning."
    ],
    [
        "mijoz_topish",
        [
            "mijoz",
            "klient",
            "buyurtma",
            "client"
        ],
        "Mijoz topish: sovuq xabar o'rniga foydali bepul audit yoki mini-yechim taklif qiling."
    ],
    [
        "mijozni_saqlash",
        [
            "doimiy mijoz",
            "retention",
            "sodiqlik"
        ],
        "Mijozni saqlab qolish: kutilganidan biroz ko'proq qiymat va o'z vaqtida aloqa bering."
    ],
    [
        "brend_qurish",
        [
            "brend",
            "obro",
            "ishonch",
            "brand"
        ],
        "Shaxsiy brend: halollik, doimiy sifat va tajribangizni ochiq ulashish ishonchni oshiradi."
    ],
    [
        "reklama_targeting",
        [
            "reklama",
            "target",
            "ads",
            "trafik"
        ],
        "Reklama yoqishdan oldin: kichik byudjetda 2–3 xil matn va rasmni A/B test qilib ko'ring."
    ],
    [
        "kontent_reja",
        [
            "kontent",
            "post",
            "video",
            "content"
        ],
        "Kontent rejasi: 70% foydali bilim, 20% tajriba/keyslar, 10% to'g'ridan-to'g'ri taklif bering."
    ],
    [
        "huquqiy_tomon",
        [
            "qonun",
            "shartnoma",
            "soliq",
            "legal"
        ],
        "Huquqiy jihatdan: barcha kelishuv va majburiyatlarni yozma shaklda mustahkamlang."
    ],
    [
        "psixologik_tayanch",
        [
            "qo'rquv",
            "stress",
            "ishonch",
            "mindset"
        ],
        "Psixologik tayanch: xato qilishdan qo'rqmang — har bir xato keyingi bosqich uchun darsdir."
    ],
    [
        "motivatsiya_intizom",
        [
            "motivatsiya",
            "intizom",
            "dangasalik",
            "discipline"
        ],
        "Intizom: kayfiyat bo'lmagan kunlarda ham kamida 10 daqiqalik minimum normani bajaring."
    ],
    [
        "soglik_balans",
        [
            "sog'liq",
            "uyqu",
            "energiya",
            "health"
        ],
        "Sog'liq balansi: uyqu va dam olishni qurbon qilmasdan barqaror sur'atda ishlang."
    ],
    [
        "oila_muvozanat",
        [
            "oila",
            "farzand",
            "uy",
            "family"
        ],
        "Oila bilan muvozanat: ish soatidan keyin telefonsiz oilaviy vaqt ajrating."
    ],
    [
        "mentor_topish",
        [
            "ustoz",
            "mentor",
            "maslahatchi",
            "coach"
        ],
        "Mentor bilan: sizdan 2–3 qadam oldinda bo'lgan mutaxassisdan aniq savollar bilan maslahat oling."
    ],
    [
        "hamjamiyat_komyuniti",
        [
            "komyuniti",
            "hamjamiyat",
            "club",
            "community"
        ],
        "Hamjamiyat: bir xil maqsadli odamlar davrasiga qo'shilish o'sishni 2 baravar tezlashtiradi."
    ],
    [
        "tajriba_almashish",
        [
            "boshqalarga",
            "o'rgatish",
            "teach",
            "share"
        ],
        "O'rgatish orqali o'sish: o'rgangan narsangizni boshqalarga tushuntirish bilimingizni mustahkamlaydi."
    ],
    [
        "sinov_mvp",
        [
            "sinov",
            "test",
            "mvp",
            "eksperiment"
        ],
        "Sinov tariqasida: katta qarordan oldin 1 haftalik kichik eksperiment o'tkazing."
    ],
    [
        "masshtablash",
        [
            "kattalashtirish",
            "scale",
            "o'sish",
            "growth"
        ],
        "Masshtablash: tizim qo'lda muammosiz ishlagandan keyingina hajmni oshiring."
    ],
    [
        "raqobat_tahlili",
        [
            "raqobatchi",
            "bozor",
            "competitor",
            "market"
        ],
        "Raqobat tahlili: raqobatchilarning zaif tomonini topib, mijozga yaxshiroq tajriba bering."
    ],
    [
        "narx_belgilash",
        [
            "narx",
            "chegirma",
            "tarif",
            "pricing"
        ],
        "Narx belgilashda: arzonlik bilan emas, sifat va kafolat bilan raqobat qiling."
    ],
    [
        "shoshilinch_vaziyat",
        [
            "favqulodda",
            "krizis",
            "inqiroz",
            "crisis"
        ],
        "Inqiroz paytida: vahimaga tushmay, xarajatlarni qisqartiring va eng ishonchli yo'nalishga diqqat qiling."
    ],
    [
        "qayta_boshlash",
        [
            "qayta",
            "boshidan",
            "restart",
            "pivot"
        ],
        "Qayta boshlashda: oldingi xatolarni tahlil qilib, yangi yo'nalishga tezroq moslashing."
    ],
    [
        "kasb_almashtirish",
        [
            "soha o'zgartirish",
            "kasb almashtirish",
            "career switch"
        ],
        "Soha o'zgartirishda: hozirgi ishingizni birdan tashlamay, parallel o'rganib zaxira yarating."
    ],
    [
        "frilans_uchun",
        [
            "frilans",
            "upwork",
            "buyurtmachi",
            "freelance"
        ],
        "Frilansda: aniq texnik topshiriq va bosqichma-bosqich to'lov tizimi bilan ishlang."
    ],
    [
        "startap_uchun",
        [
            "startap",
            "asoschi",
            "founder",
            "startup"
        ],
        "Startapda: foydalanuvchilar bilan har hafta gaplashib, gipotezalarni tez sinang."
    ],
    [
        "biznes_egasi",
        [
            "biznes",
            "tadbirkor",
            "kompaniya",
            "owner"
        ],
        "Biznes egasi sifatida: har bir ishni o'zingiz qilmay, tizim va delegatsiyani yo'lga qo'ying."
    ],
    [
        "ish_qidirish",
        [
            "ish topish",
            "vakansiya",
            "rezyume",
            "job"
        ],
        "Ish qidirishda: har kuni 5 ta mos vakansiyaga shaxsiylashtirilgan xat bilan ariza yuboring."
    ],
    [
        "liderlik_boshqaruv",
        [
            "rahbar",
            "lider",
            "boshqaruv",
            "lead"
        ],
        "Lider sifatida: jamoaga yo'nalish bering, to'siqlarni olib tashlang va mas'uliyatni taqsimlang."
    ],
    [
        "vaqt_yetishmasligi",
        [
            "vaqt yo'q",
            "ulgurmayapman",
            "deadline"
        ],
        "Vaqt yetishmasa: ikkinchi darajali ishlarni kechiktirib, faqat asosiy 1–2 vazifani bajaring."
    ],
    [
        "charchoq_oldini_olish",
        [
            "charchadim",
            "burnout",
            "toliqish"
        ],
        "Charchoqni oldini olish: ish bloklari orasida 10 daqiqa ekransiz tanaffus qiling."
    ],
    [
        "ingliz_tili_bilan",
        [
            "inglizcha",
            "english",
            "til bilan"
        ],
        "Ingliz tilini qo'shish: atamalar va hujjatlarni asl ingliz tilida o'qishga odatlaning."
    ],
    [
        "rus_tili_bilan",
        [
            "ruscha",
            "russian",
            "rus tili"
        ],
        "Rus tilidagi manbalar: qo'shimcha amaliy forumlar va mahalliy tajribalardan foydalaning."
    ],
    [
        "kitob_va_nazariya",
        [
            "kitob",
            "maqola",
            "manba",
            "theory"
        ],
        "Nazariya: faqat eng sara 1–2 ta asosiy kitob yoki hujjatni chuqur o'qing."
    ],
    [
        "amaliyot_loyiha",
        [
            "amaliyot",
            "loyiha",
            "real",
            "practice"
        ],
        "Amaliyot: har bir o'rgangan yangi tushunchani darhol kichik real vazifada sinab ko'ring."
    ],
    [
        "kod_sifati",
        [
            "toza kod",
            "clean code",
            "refactor"
        ],
        "Kod sifati: tushunarli nomlar bering, funksiyalarni qisqa tuting va test yozing."
    ],
    [
        "dizayn_estetika",
        [
            "chiroyli",
            "dizayn",
            "ko'rinish",
            "ui"
        ],
        "Dizayn va ko'rinish: bo'sh joy (whitespace), kontrast va oddiylikni saqlang."
    ],
    [
        "tezlik_optimizatsiya",
        [
            "tezlik",
            "sekin",
            "optimizatsiya",
            "performance"
        ],
        "Tezlikni oshirish: avval eng ko'p vaqt olayotgan qismni (bottleneck) o'lchab toping."
    ],
    [
        "ma'lumot_saqlash",
        [
            "baza",
            "arxiv",
            "saqlash",
            "storage"
        ],
        "Ma'lumot saqlash: muhim fayllarni bulutda va mahalliy diskda 2 nusxada saqlang."
    ],
    [
        "tarmoq_ulanish",
        [
            "api",
            "internet",
            "tarmoq",
            "network"
        ],
        "Tarmoq va integratsiya: uzilishlar va xato javoblar (timeout/retry) uchun zaxira reja qo'ying."
    ],
    [
        "mobil_ilova_uchun",
        [
            "ilova",
            "android",
            "ios",
            "mobile"
        ],
        "Mobil foydalanuvchilar uchun: barmoq bilan bosishga qulay tugmalar va tezkor yuklanishni ta'minlang."
    ],
    [
        "veb_sayt_uchun",
        [
            "sayt",
            "veb",
            "browser",
            "web"
        ],
        "Veb formatda: mobil ekranlarga moslashuv (responsive) va SEO asoslarini unutmang."
    ],
    [
        "ijtimoiy_tarmoq",
        [
            "instagram",
            "telegram",
            "tiktok",
            "social"
        ],
        "Ijtimoiy tarmoqlarda: qisqa, tushunarli va saqlab qo'yishga arziydigan kontent ulashing."
    ],
    [
        "youtube_uchun",
        [
            "youtube",
            "video",
            "kanal"
        ],
        "Video formatda: birinchi 10 soniyada asosiy foydani ko'rsating va aniq ovoz yozing."
    ],
    [
        "hujjatlashtirish",
        [
            "hujjat",
            "yozish",
            "docs",
            "notes"
        ],
        "Hujjatlashtirish: kelajakda o'zingiz va jamoa tushunishi uchun muhim qarorlarni yozib boring."
    ],
    [
        "taqdimot_pitch",
        [
            "taqdimot",
            "pitch",
            "slayd",
            "demo"
        ],
        "Taqdimotda: raqamlar va real misollar bilan 3 daqiqada asosiy qiymatni ko'rsating."
    ],
    [
        "muzokara_kelishuv",
        [
            "kelishuv",
            "muzokara",
            "shart",
            "deal"
        ],
        "Muzokarada: ikkala tomon ham yutadigan (win-win) yechimni taklif qiling."
    ],
    [
        "sotuv_oshirish",
        [
            "sotuv",
            "savdo",
            "konversiya",
            "sales"
        ],
        "Sotuvni oshirish: mijozning shubhasini kafolat va real mijoz sharhlari bilan kamaytiring."
    ],
    [
        "mijoz_fikri",
        [
            "fikr",
            "sharh",
            "feedback",
            "review"
        ],
        "Fikr-mulohaza: tanqidni shaxsiy qabul qilmay, mahsulotni yaxshilash imkoniyati deb biling."
    ],
    [
        "eksport_xizmat",
        [
            "eksport",
            "chetga",
            "upwork",
            "global"
        ],
        "Xizmat eksporti: vaqt mintaqasi va xalqaro aloqa madaniyatiga qat'iy rioya qiling."
    ],
    [
        "passiv_tizim",
        [
            "passiv",
            "tizim",
            "doimiy",
            "passive"
        ],
        "Tizimli daromad: bir marta sifatli qurilgan aktivni muntazam yangilab turing."
    ],
    [
        "zaxira_reja",
        [
            "zaxira",
            "plan b",
            "backup"
        ],
        "Zaxira reja (Plan B): asosiy reja ishlamasa, darhol o'tish mumkin bo'lgan muqobil variant tayyorlang."
    ],
    [
        "ekologik_yondashuv",
        [
            "ekologiya",
            "yashil",
            "tabiat",
            "eco"
        ],
        "Ekologik yondashuv: ortiqcha qog'oz, plastik va energiya sarfini kamaytiring."
    ],
    [
        "qishki_mavsum",
        [
            "qish",
            "sovuq",
            "winter"
        ],
        "Qishki mavsumda: immunitet, issiq kiyim va uy ichidagi yorug'lik/energiyaga e'tibor bering."
    ],
    [
        "yozgi_mavsum",
        [
            "yoz",
            "issiq",
            "ta'til",
            "summer"
        ],
        "Yozgi mavsumda: suv ichish tartibini oshiring va ta'til vaqtini yangi ko'nikmaga sarflang."
    ],
    [
        "sayohat_payti",
        [
            "sayohat",
            "safar",
            "yo'lda",
            "travel"
        ],
        "Safar paytida: oflayn rejim, ixcham yuk va muhim hujjatlarning raqamli nusxasini oling."
    ],
    [
        "uy_sharoitida",
        [
            "uyda",
            "xonada",
            "home"
        ],
        "Uy sharoitida: chalg'ituvchi omillarni kamaytirib, sokin va tartibli muhit yarating."
    ],
    [
        "ofis_muhiti",
        [
            "ofisda",
            "ishxona",
            "office"
        ],
        "Ofis muhitida: chuqur ish soatlari uchun naushnik va aniq taqvim bloklaridan foydalaning."
    ],
    [
        "minimal_xarajat",
        [
            "arzonroq",
            "chegirma",
            "tejamkor",
            "budget"
        ],
        "Xarajatlarni optimallashtirish: oldin mavjud resurslardan maksimal foydalaning."
    ],
    [
        "yuqori_sifat",
        [
            "premium",
            "mukammal",
            "eng yaxshi",
            "top"
        ],
        "Yuqori sifat standarti: mayda detallarga e'tibor bering — aynan ular farq yaratadi."
    ],
    [
        "tezkor_tekshiruv",
        [
            "checklist",
            "ro'yxat",
            "qisqa",
            "quick"
        ],
        "Tezkor tekshiruv: ishni yakunlashdan oldin asosiy 3 ta talab bajarilganini tekshiring."
    ],
    [
        "chuqur_fokus",
        [
            "chuqur",
            "deep work",
            "konsentratsiya"
        ],
        "Chuqur fokus: bildirishnomalarni o'chirib, 90 daqiqa faqat bitta vazifa bilan shug'ullaning."
    ],
    [
        "yangi_boshlanish",
        [
            "yangi yil",
            "dushanba",
            "yangi bosqich",
            "fresh"
        ],
        "Yangi bosqich: o'tgan davrdan 3 ta saboq chiqarib, bugundan kichik harakatni boshlang."
    ],
    [
        "yakuniy_bosqich",
        [
            "yakunlash",
            "bitirish",
            "finish",
            "launch"
        ],
        "Yakuniy bosqich: oxirgi 10% mayda ishlarni kechiktirmay yakunlab, natijani omмага chiqaring."
    ]
]


def build_10000_topic_dataset() -> tuple[list[tuple[str, int, int]], int]:
    """Generates 10,000+ unique (domain x context) training pairs using all domain prompts & context keywords."""
    dataset: list[tuple[str, int, int]] = []
    prompts_by_domain: dict[int, list[str]] = {i: [] for i in range(len(TOPIC_NAMES))}
    for text, d_idx in BASE_PROMPTS:
        prompts_by_domain[d_idx].append(text)

    for d_idx in range(len(TOPIC_NAMES)):
        d_prompts = prompts_by_domain[d_idx]
        d_title = ADVICE_RESPONSES[TOPIC_NAMES[d_idx]]["title"]
        for c_idx, (c_name, c_words, _) in enumerate(CONTEXT_ANGLES):
            base_q = d_prompts[c_idx % len(d_prompts)]
            kw = c_words[d_idx % len(c_words)]
            dataset.append((f"{base_q} {d_title} ({kw})", d_idx, c_idx))
    return dataset, len(TOPIC_NAMES) * len(CONTEXT_ANGLES)


class PromptTokenizer:
    _RE = re.compile(r"[A-Za-z0-9_']+", re.UNICODE)
    _STOPWORDS = {
        "va", "yoki", "uchun", "bilan", "bo'yicha", "qanday", "qilsam", "bo'ladi",
        "mumkin", "kerak", "nima", "maslahat", "ber", "haqida", "orqali",
        "how", "to", "and", "the", "for", "in", "of", "a", "an", "is", "are",
        "advice", "tips", "best", "can", "i", "my", "me", "help"
    }

    def __init__(self, texts: list[str] | None = None, vocab: list[str] | None = None):
        if vocab is not None:
            self.words = list(vocab)
        elif texts is not None:
            wset = set()
            for t in texts:
                for feat in self._extract_tokens(t):
                    wset.add(feat)
            self.words = ["<unk>"] + sorted(wset)
        else:
            raise ValueError("Provide texts or vocab.")
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)

    @classmethod
    def _split(cls, text: str) -> list[str]:
        words = [w.lower() for w in cls._RE.findall(text)]
        filtered = [w for w in words if w not in cls._STOPWORDS]
        return filtered if filtered else words

    @classmethod
    def _extract_tokens(cls, text: str) -> list[str]:
        words = cls._split(text)
        feats: list[str] = []
        for i, w in enumerate(words):
            feats.append(w)
            if len(w) >= 4:
                feats.append(f"p4:{w[:4]}")
            if len(w) >= 5:
                feats.append(f"p5:{w[:5]}")
            if len(w) >= 3:
                for j in range(len(w) - 2):
                    feats.append(f"c3:{w[j:j+3]}")
            if i + 1 < len(words):
                feats.append(f"bg:{w}_{words[i+1]}")
        return feats

    def encode_bow(self, text: str) -> np.ndarray:
        vec = np.zeros((self.vocab_size,), dtype=np.float32)
        feats = self._extract_tokens(text)
        if not feats:
            vec[0] = 1.0
            return vec
        for tok in feats:
            if tok in self.stoi:
                weight = 1.2 if ":" not in tok else (0.9 if tok.startswith("bg:") else 0.5)
                vec[self.stoi[tok]] += weight
            else:
                vec[0] += 0.1
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.words}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PromptTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * (x ** 2))


class ChatV3Model:
    """Dual-Head Residual GELU MLP covering 10,000 topics (100 domains x 100 contexts)."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 192,
        n_domains: int = len(TOPIC_NAMES),
        n_contexts: int = len(CONTEXT_ANGLES),
        seed: int = 42,
    ):
        self.config = {
            "vocab_size": int(vocab_size),
            "hidden_dim": int(hidden_dim),
            "n_domains": int(n_domains),
            "n_contexts": int(n_contexts),
        }
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0.0, 0.07, (vocab_size, hidden_dim)).astype(np.float32),
            "b1": np.zeros((hidden_dim,), dtype=np.float32),
            "w2": rng.normal(0.0, 0.06, (hidden_dim, hidden_dim)).astype(np.float32),
            "b2": np.zeros((hidden_dim,), dtype=np.float32),
            "w_dom": rng.normal(0.0, 0.08, (hidden_dim, n_domains)).astype(np.float32),
            "b_dom": np.zeros((n_domains,), dtype=np.float32),
            "w_ctx": rng.normal(0.0, 0.08, (hidden_dim, n_contexts)).astype(np.float32),
            "b_ctx": np.zeros((n_contexts,), dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.params["w1"] + self.params["b1"]
        h1 = gelu(z1)
        z2 = h1 @ self.params["w2"] + self.params["b2"]
        h2 = h1 + 0.5 * gelu(z2)
        logits_dom = h2 @ self.params["w_dom"] + self.params["b_dom"]
        logits_ctx = h2 @ self.params["w_ctx"] + self.params["b_ctx"]
        return logits_dom, logits_ctx, {"x": x, "z1": z1, "h1": h1, "z2": z2, "h2": h2}

    def train(
        self,
        tokenizer: PromptTokenizer,
        dataset: list[tuple[str, int, int]],
        steps: int = 2000,
        batch_size: int = 256,
        lr: float = 0.012,
    ) -> None:
        X = np.stack([tokenizer.encode_bow(t) for t, _, _ in dataset])
        Y_dom = np.array([d for _, d, _ in dataset], dtype=np.int64)
        Y_ctx = np.array([c for _, _, c in dataset], dtype=np.int64)
        n = len(dataset)
        t0 = time.time()
        rng = np.random.default_rng(123)
        beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

        for step in range(1, steps + 1):
            idx = rng.integers(0, n, size=batch_size)
            xb, ydb, ycb = X[idx], Y_dom[idx], Y_ctx[idx]

            ld, lc, cache = self.forward(xb)
            pd = softmax(ld, axis=-1)
            pc = softmax(lc, axis=-1)

            loss_d = float(np.mean(-np.log(np.clip(pd[np.arange(batch_size), ydb], 1e-9, 1.0))))
            loss_c = float(np.mean(-np.log(np.clip(pc[np.arange(batch_size), ycb], 1e-9, 1.0))))
            loss = loss_d + loss_c

            d_ld = pd.copy()
            d_ld[np.arange(batch_size), ydb] -= 1.0
            d_ld /= batch_size

            d_lc = pc.copy()
            d_lc[np.arange(batch_size), ycb] -= 1.0
            d_lc /= batch_size

            grads = {
                "w_dom": cache["h2"].T @ d_ld,
                "b_dom": np.sum(d_ld, axis=0),
                "w_ctx": cache["h2"].T @ d_lc,
                "b_ctx": np.sum(d_lc, axis=0),
            }
            dh2 = d_ld @ self.params["w_dom"].T + d_lc @ self.params["w_ctx"].T
            dz2 = (dh2 * 0.5) * gelu_grad(cache["z2"])
            grads["w2"] = cache["h1"].T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

            dh1 = dh2 + dz2 @ self.params["w2"].T
            dz1 = dh1 * gelu_grad(cache["z1"])
            grads["w1"] = cache["x"].T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
            b1c, b2c = 1.0 - beta1**step, 1.0 - beta2**step
            for k, p in self.params.items():
                g = grads[k] + wd * p
                self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
                self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
                p -= cur_lr * (self.m[k] / b1c) / (np.sqrt(self.v[k] / b2c) + eps)

            if step == 1 or step % 400 == 0 or step == steps:
                acc_d = float(np.mean(np.argmax(pd, axis=-1) == ydb)) * 100.0
                acc_c = float(np.mean(np.argmax(pc, axis=-1) == ycb)) * 100.0
                print(
                    f"[ChatV3-10K] step {step:4d}/{steps} | loss: {loss:.4f} "
                    f"| dom_acc: {acc_d:.1f}% | ctx_acc: {acc_c:.1f}% | {time.time() - t0:.2f}s"
                )

    def advise(self, tokenizer: PromptTokenizer, prompt: str, effort: str = "high", context_history: list[str] | None = None) -> tuple[str, list[str]]:
        full_query = (" ".join(context_history[-2:]) + " " + prompt).strip() if context_history else prompt
        x = tokenizer.encode_bow(full_query)[None, :]
        ld, lc, _ = self.forward(x)
        pd = softmax(ld, axis=-1)[0]
        pc = softmax(lc, axis=-1)[0]

        dom_idx = int(np.argmax(pd))
        ctx_idx = int(np.argmax(pc))
        topic_key = TOPIC_NAMES[dom_idx]
        ctx_key, _, ctx_tip = CONTEXT_ANGLES[ctx_idx]
        d = ADVICE_RESPONSES[topic_key]
        tag = f"{topic_key}__{ctx_key}"

        if effort == "low":
            return f"{d['title']}: {d['steps'][0]}", [tag]

        lines = [f"{d['title']}:", *d["steps"]]
        if effort == "high":
            lines.append(f"\nYo'nalish ({ctx_key}): {ctx_tip}")
            lines.append(f"Eslatma: {d['warning']}")

        return "\n".join(lines), [tag]

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
        np.savez(weights_path, **self.params)
        Path(config_path).write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, weights_path: str | Path, config_path: str | Path) -> "ChatV3Model":
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model = cls(**cfg)
        loaded = np.load(weights_path)
        for k in model.params:
            model.params[k] = loaded[k].astype(np.float32)
        return model


def run_gemini_api(prompt: str) -> str:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Gemini API mode requires `pip install google-genai`.") from exc
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable to use `--mode gemini`.")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[f"O'zbek tilida amaliy, aniq va samimiy maslahat ber:\n{prompt}"]
    )
    return resp.text or ""


def get_or_train_chat_model(model_dir: Path, steps: int = 2000, force_train: bool = False) -> tuple[ChatV3Model, PromptTokenizer]:
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "chat_v3_weights.npz"
    config_path = model_dir / "chat_v3_config.json"
    vocab_path = model_dir / "chat_v3_vocab.json"

    if not force_train and weights_path.exists() and config_path.exists() and vocab_path.exists():
        return ChatV3Model.load(weights_path, config_path), PromptTokenizer.load(vocab_path)

    dataset, total_topics = build_10000_topic_dataset()
    extra_texts = [t for t, _ in BASE_PROMPTS] + [" ".join(cw) for _, cw, _ in CONTEXT_ANGLES]
    tokenizer = PromptTokenizer(texts=[t for t, _, _ in dataset] + extra_texts)
    model = ChatV3Model(vocab_size=tokenizer.vocab_size)
    print(f"Initializing Chat v3.0 (vocab={tokenizer.vocab_size}, topics={total_topics} [100x100])...")
    model.train(tokenizer, dataset, steps=steps)
    model.save(weights_path, config_path)
    tokenizer.save(vocab_path)
    print(f"Saved Chat v3.0 (10,000-topic) checkpoint to: {model_dir}")
    return model, tokenizer



def get_token_balance(token_file: Path, default_tokens: int = 1000) -> int:
    if not token_file.exists():
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(json.dumps({"tokens": default_tokens}), encoding="utf-8")
        return default_tokens
    data = json.loads(token_file.read_text(encoding="utf-8"))
    return max(0, int(data.get("tokens", default_tokens)))


def spend_tokens(token_file: Path, cost: int) -> tuple[bool, int]:
    bal = get_token_balance(token_file)
    if bal <= 0:
        return False, 0
    new_bal = max(0, bal - cost)
    token_file.write_text(json.dumps({"tokens": new_bal}), encoding="utf-8")
    return True, new_bal


EFFORT_TOKEN_COST = {"low": 5, "medium": 10, "high": 15}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat v3.0 Gemini-Edition AI Advisor (10,000 Topics)")
    parser.add_argument("--model-dir", type=str, default="./chat_v3_checkpoint", help="Directory for weights")
    parser.add_argument("--mode", choices=["local", "gemini"], default="local", help="Inference backend")
    parser.add_argument("--train", action="store_true", help="Train or retrain Chat v3.0")
    parser.add_argument("--steps", type=int, default=2000, help="Training steps (default: 2000)")
    parser.add_argument("--prompt", type=str, default=None, help="Question or advice request")
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="high", help="Advice detail level")
    parser.add_argument("--chat", action="store_true", help="Interactive multi-turn advisor chat")
    args = parser.parse_args()

    token_file = Path(args.model_dir) / "token_balance.json"
    if args.mode == "gemini":
        ok, left = spend_tokens(token_file, 20)
        if not ok:
            print("\nTokenlaringiz tugadi (0 qoldi). AI dan foydalanish bloklandi.")
            return
        q = args.prompt or "Menga kunlik rivojlanish bo'yicha maslahat ber"
        print(f"\n[Qolgan balans: {left} token]\n" + run_gemini_api(q))
        return

    model, tokenizer = get_or_train_chat_model(Path(args.model_dir), steps=args.steps, force_train=args.train)

    if args.prompt:
        cost = EFFORT_TOKEN_COST.get(args.effort, 15)
        ok, left = spend_tokens(token_file, cost)
        if not ok:
            print("\nTokenlaringiz tugadi (0 qoldi). AI dan foydalanish bloklandi.")
            return
        reply, tags = model.advise(tokenizer, args.prompt, effort=args.effort)
        print(f"\n[{' + '.join(tags)} | Qolgan balans: {left} token]\n{reply}")
        return

    if args.chat:
        print("\nChat v3.0 (10,000-Topic) ('exit' bilan chiqish)\n" + "-" * 50)
        history: list[str] = []
        while True:
            try:
                user_in = input("Siz: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in or user_in.lower() in {"exit", "quit"}:
                break
            cost = EFFORT_TOKEN_COST.get(args.effort, 15)
            ok, left = spend_tokens(token_file, cost)
            if not ok:
                print("\nTokenlaringiz tugadi (0 qoldi). AI dan foydalanish bloklandi.")
                break
            reply, _ = model.advise(tokenizer, user_in, effort=args.effort, context_history=history)
            history.append(user_in)
            print(f"\nChat v3.0 (Qolgan balans: {left} token):\n{reply}\n")
        return

    for q in [
        "Dasturlashni qayerdan boshlasam bo'ladi? (talaba)",
        "Uzum Market yoki onlayn do'kon ochish (xalqaro)",
    ]:
        reply, tags = model.advise(tokenizer, q, effort=args.effort)
        print(f"\nSavol: {q}\n[{' + '.join(tags)}]\n{reply}\n" + "-" * 50)


if __name__ == "__main__":
    main()