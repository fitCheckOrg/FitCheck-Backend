-- B21 (2026-12-04): upload gate + garment construction on closet_items.
-- Run once in the Supabase SQL Editor. Safe to run twice.
alter table closet_items add column if not exists closure_type text;      -- buttons | zip | none | unknown
alter table closet_items add column if not exists closure_extent text;    -- full | placket | null
alter table closet_items add column if not exists closure_source text;    -- ai | user
alter table closet_items add column if not exists material_source text;   -- ai | user
alter table closet_items add column if not exists gate_version text;      -- e.g. g1
alter table closet_items add column if not exists gate_result jsonb;      -- the gate's checks and verdict

-- Items whose material was edited by hand before B21 keep it: mark them as the user's.
update closet_items set material_source = 'user'
where material is not null and material_source is null;
