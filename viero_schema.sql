-- Viero AI — PostgreSQL / Supabase Schema

CREATE TABLE IF NOT EXISTS users (
  id SERIAL PRIMARY KEY,
  firebase_uid VARCHAR(128) UNIQUE,
  email VARCHAR(255) UNIQUE NOT NULL,
  full_name VARCHAR(120) DEFAULT 'Foydalanuvchi',
  password_hash VARCHAR(255) NOT NULL DEFAULT '',
  plan_key VARCHAR(32) NOT NULL DEFAULT 'standart',
  tokens INTEGER NOT NULL DEFAULT 1000,
  plan_expires_at TIMESTAMPTZ,
  last_daily_bonus_date VARCHAR(10) DEFAULT '',
  last_monthly_reset VARCHAR(7) DEFAULT '',
  created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS ix_users_firebase_uid ON users (firebase_uid);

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

CREATE TABLE IF NOT EXISTS billing_settings (
  id SERIAL PRIMARY KEY,
  pro_price VARCHAR(120) DEFAULT 'Narxi keyinroq belgilanadi',
  plus_price VARCHAR(120) DEFAULT 'Narxi keyinroq belgilanadi',
  ultra_price VARCHAR(120) DEFAULT 'Narxi keyinroq belgilanadi',
  card_number VARCHAR(160) DEFAULT '8600 0000 0000 0000 (Ism Familiya)',
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS telegram_link_tokens (
  id SERIAL PRIMARY KEY,
  token VARCHAR(80) UNIQUE NOT NULL,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  plan_key VARCHAR(32) NOT NULL,
  status VARCHAR(24) NOT NULL DEFAULT 'pending',
  telegram_chat_id VARCHAR(64) DEFAULT '',
  created_at TIMESTAMPTZ DEFAULT NOW(),
  approved_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS cli_licenses (
  id SERIAL PRIMARY KEY,
  license_key VARCHAR(96) UNIQUE NOT NULL,
  device_id_hash VARCHAR(128) NOT NULL,
  plan_key VARCHAR(32) NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  last_seen_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS usage_tickets (
  id SERIAL PRIMARY KEY,
  ticket_hash VARCHAR(128) UNIQUE NOT NULL,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  model_name VARCHAR(64) NOT NULL,
  cost INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  used BOOLEAN NOT NULL DEFAULT FALSE,
  refunded BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
