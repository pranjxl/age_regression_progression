import { createClient } from "@supabase/supabase-js";

const URL = import.meta.env.VITE_SUPABASE_URL;
const KEY = import.meta.env.VITE_SUPABASE_ANON_KEY;

export const configured = Boolean(URL && KEY);
export const supabase = configured ? createClient(URL, KEY) : null;
const BUCKET = "faces";

export const publicUrl = (path) =>
  supabase.storage.from(BUCKET).getPublicUrl(path).data.publicUrl;

export async function getWorkerInfo() {
  if (!configured) return { online: false, gpu: null, queue: 0 };
  const { data, error } = await supabase.rpc("worker_info");
  if (error) throw error;
  return data ?? { online: false, gpu: null, queue: 0 };
}

const ERRORS = {
  worker_offline: "The GPU worker just went offline. Try again when the light is back on.",
  queue_full: "Five photos are already in the queue. Wait a minute and try again.",
  bad_path: "The upload was rejected. Choose the photo again.",
};

function friendly(error) {
  const key = Object.keys(ERRORS).find((k) => error?.message?.includes(k));
  return new Error(key ? ERRORS[key] : error?.message || "Something went wrong.");
}

/** Downscale to max 1600px and re-encode as JPEG before upload. */
export async function prepareImage(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.92));
}

export async function submitJob(blob, params) {
  const path = `inputs/${crypto.randomUUID()}.jpg`;
  const up = await supabase.storage.from(BUCKET).upload(path, blob, {
    contentType: "image/jpeg",
    upsert: false,
  });
  if (up.error) throw friendly(up.error);
  const { data, error } = await supabase.rpc("submit_job", {
    p_input_path: path,
    p_params: params,
  });
  if (error) throw friendly(error);
  return data; // job id
}

export async function getJob(id) {
  const { data, error } = await supabase.rpc("get_job", { p_id: id });
  if (error) throw friendly(error);
  return data;
}
