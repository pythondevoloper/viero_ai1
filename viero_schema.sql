-- Viero AI — PostgreSQL / Supabase Schema

CREATE TABLE IF NOT EXISTS users (
  id SERIAL PRIMARY KEY,
  email VARCHAR(255) UNIQUE NOT NULL,
  full_name VARCHAR(120) DEFAULT 'Foydalanuvchi',
  password_hash VARCHAR(255) NOT NULL,
  plan_key VARCHAR(32) NOT NULL DEFAULT 'standart',
  tokens INTEGER NOT NULL DEFAULT 1000,
  plan_expires_at TIMESTAMPTZ,
  last_daily_bonus_date VARCHAR(10) DEFAULT '',
  last_monthly_reset VARCHAR(7) DEFAULT '',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS activation_codes (
  id SERIAL PRIMARY KEY,
  code VARCHAR(64) UNIQUE NOT NULL,
  plan_key VARCHAR(32) NOT NULL,
  issued_to_email VARCHAR(255) DEFAULT '',
  used BOOLEAN NOT NULL DEFAULT FALSE,
  used_by_email VARCHAR(255) DEFAULT '',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS token_usage_logs (
  id SERIAL PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  model_name VARCHAR(64) NOT NULL,
  cost INTEGER NOT NULL,
  remaining_tokens INTEGER NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS support_tickets (
  id SERIAL PRIMARY KEY,
  ticket_code VARCHAR(24) UNIQUE NOT NULL,
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  category VARCHAR(64) NOT NULL,
  contact VARCHAR(120) DEFAULT '',
  message TEXT NOT NULL,
  plan_name VARCHAR(32) DEFAULT 'Standart',
  status VARCHAR(32) NOT NULL DEFAULT 'Yuborildi',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chats (
  id SERIAL PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  client_chat_id VARCHAR(64) NOT NULL,
  title VARCHAR(120) DEFAULT 'Yangi suhbat',
  folder VARCHAR(32) DEFAULT 'Umumiy',
  pinned BOOLEAN DEFAULT FALSE,
  messages_json TEXT DEFAULT '[]',
  updated_at TIMESTAMPTZ DEFAULT NOW()
);
