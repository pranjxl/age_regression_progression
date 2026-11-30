-- ============================================================================
-- Age Regression & Progression — live demo backend (Supabase, free plan)
-- Paste this whole file into Supabase → SQL Editor → Run. Safe to re-run.
--
-- Security model
--   • Browser (anon key)   : can upload into faces/inputs/ and call 3 RPCs only.
--   • Your PC worker       : uses the service_role key (bypasses RLS). NEVER put
--                            that key in the frontend or commit it to git.
-- ============================================================================

-- ── Tables ──────────────────────────────────────────────────────────────────
create table if not exists public.jobs (
  id           uuid primary key default gen_random_uuid(),
  created_at   timestamptz not null default now(),
  status       text not null default 'pending'
               check (status in ('pending', 'processing', 'done', 'error')),
  input_path   text not null,
  params       jsonb not null default '{}'::jsonb,
  result       jsonb,
  error        text,
  started_at   timestamptz,
  finished_at  timestamptz
);
create index if not exists jobs_status_created_idx on public.jobs (status, created_at);

create table if not exists public.worker_status (
  id         int primary key default 1 check (id = 1),
  last_seen  timestamptz,
  gpu        text,
  info       jsonb
);
insert into public.worker_status (id) values (1) on conflict (id) do nothing;

-- RLS on, and NO policies → anon/authenticated cannot read or write these
-- tables directly. Everything public goes through the functions below.
alter table public.jobs          enable row level security;
alter table public.worker_status enable row level security;

-- ── RPC: is the GPU worker online? ──────────────────────────────────────────
create or replace function public.worker_info()
returns jsonb
language sql stable security definer set search_path = public
as $$
  select jsonb_build_object(
    'online',    coalesce(w.last_seen > now() - interval '30 seconds', false),
    'gpu',       w.gpu,
    'last_seen', w.last_seen,
    'queue',     (select count(*) from jobs where status in ('pending', 'processing'))
  )
  from worker_status w where w.id = 1;
$$;

-- ── RPC: submit a job (after uploading the image) ───────────────────────────
create or replace function public.submit_job(p_input_path text, p_params jsonb)
returns uuid
language plpgsql volatile security definer set search_path = public
as $$
declare
  v_id      uuid;
  v_last    timestamptz;
  v_pending int;
begin
  select last_seen into v_last from worker_status where id = 1;
  if v_last is null or v_last < now() - interval '30 seconds' then
    raise exception 'worker_offline';
  end if;

  select count(*) into v_pending from jobs where status in ('pending', 'processing');
  if v_pending >= 5 then
    raise exception 'queue_full';
  end if;

  if p_input_path !~ '^inputs/[0-9a-f-]{36}\.(jpg|jpeg|png|webp)$' then
    raise exception 'bad_path';
  end if;

  insert into jobs (input_path, params)
  values (p_input_path, coalesce(p_params, '{}'::jsonb))
  returning id into v_id;
  return v_id;
end;
$$;

-- ── RPC: poll one job by its (unguessable) id ───────────────────────────────
create or replace function public.get_job(p_id uuid)
returns jsonb
language sql stable security definer set search_path = public
as $$
  select jsonb_build_object(
    'id',     j.id,
    'status', j.status,
    'result', j.result,
    'error',  j.error,
    'queue_position', (select count(*) from jobs q
                       where q.status = 'pending' and q.created_at < j.created_at)
  )
  from jobs j where j.id = p_id;
$$;

revoke all on function public.worker_info()            from public;
revoke all on function public.submit_job(text, jsonb)  from public;
revoke all on function public.get_job(uuid)            from public;
grant execute on function public.worker_info()           to anon, authenticated;
grant execute on function public.submit_job(text, jsonb) to anon, authenticated;
grant execute on function public.get_job(uuid)           to anon, authenticated;

-- ── Storage bucket ──────────────────────────────────────────────────────────
-- Public read (results are shown via public URL; paths are random UUIDs and
-- the worker deletes everything after ~15 minutes). 5 MB cap, images only.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('faces', 'faces', true, 5242880,
        array['image/jpeg', 'image/png', 'image/webp'])
on conflict (id) do update
  set public = excluded.public,
      file_size_limit = excluded.file_size_limit,
      allowed_mime_types = excluded.allowed_mime_types;

drop policy if exists "anon can upload inputs" on storage.objects;
create policy "anon can upload inputs"
  on storage.objects for insert to anon, authenticated
  with check (bucket_id = 'faces' and (storage.foldername(name))[1] = 'inputs');
