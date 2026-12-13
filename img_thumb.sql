-- IMG-THUMB-1 (2026-12-13): small grid pictures. Run once in the Supabase SQL Editor
-- BEFORE starting the new code (the upload saves these columns). Safe to run twice.
alter table closet_items add column if not exists small_url text;          -- 640 px WebP, null = not made yet
alter table closet_items add column if not exists small_version smallint;  -- workers/wardrobe/small.SMALL_VERSION
