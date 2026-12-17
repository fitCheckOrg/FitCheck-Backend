-- UPLOAD-SAFE-1 (2026-12-17): draft pieces + safe retries.
-- Plan: claude/UPLOAD_SAFE_1_PLAN_2026-12-17.md. Run once in the Supabase SQL Editor BEFORE
-- starting the new code. Safe to run twice.

-- A new piece uploaded with draft=true waits here (never in closet_items) until Keep.
create table if not exists closet_drafts (
  item_id     uuid primary key,
  user_id     uuid not null references profiles(id) on delete cascade,
  item_row    jsonb not null,          -- the closet_items row exactly as it is inserted on Keep
  image_keys  text[] not null,         -- its S3 files (deleted on discard / expiry)
  created_at  timestamptz not null default now(),
  expires_at  timestamptz not null
);
create index if not exists closet_drafts_user_idx    on closet_drafts (user_id, created_at);
create index if not exists closet_drafts_expires_idx on closet_drafts (expires_at);

-- Idempotency-Key outcomes (24 h). Only the outcome, never the image or a link.
create table if not exists upload_requests (
  user_id      uuid not null references profiles(id) on delete cascade,
  idem_key     text not null,          -- the app's Idempotency-Key
  route        text not null,          -- upload | upload:draft | photo:<item_id>
  fingerprint  text not null,          -- sha256 of the photo
  status       text not null check (status in ('processing', 'stored', 'refused')),
  item_id      uuid,
  http_status  smallint,
  error        jsonb,                  -- {code, message} of a refusal
  started_at   timestamptz not null default now(),
  finished_at  timestamptz,
  expires_at   timestamptz not null,
  primary key (user_id, idem_key)
);
create index if not exists upload_requests_expires_idx on upload_requests (expires_at);

-- Backend only (the service key bypasses this; the app can't read or write these tables).
alter table closet_drafts   enable row level security;
alter table upload_requests enable row level security;

-- Check: both tables exist and are empty.
select 'closet_drafts' as tbl, count(*) from closet_drafts
union all
select 'upload_requests', count(*) from upload_requests;
