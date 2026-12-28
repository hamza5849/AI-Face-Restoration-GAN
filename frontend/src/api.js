// Empty means "same address as this page". Set VITE_API_URL only when the
// backend is hosted somewhere else.
const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

const OFFLINE = "Could not connect to the restoration server.";

export async function isReady() {
  try {
    return (await fetch(`${API_URL}/health`)).ok;
  } catch {
    return false;
  }
}

async function restoreWithFlask(file, strength, signal) {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("strength", strength);

  let response;
  try {
    response = await fetch(`${API_URL}/restore`, {
      method: "POST",
      body: formData,
      signal,
    });
  } catch {
    throw new Error(OFFLINE);
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Restoration failed.");
  if (!data.image) throw new Error("The server did not return a restored image.");
  return data.image;
}

function toBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1] || "");
    reader.onerror = () => reject(new Error("Could not read this file."));
    reader.readAsDataURL(file);
  });
}

let connection;

// Hugging Face's shared GPU only accepts calls made through Gradio's client
async function restoreWithGradio(file, strength) {
  const image = await toBase64(file);

  if (!connection) {
    connection = import("@gradio/client").then(({ Client }) =>
      Client.connect(API_URL || window.location.origin)
    );
  }

  let app;
  try {
    app = await connection;
  } catch {
    connection = undefined; // let the next attempt connect again
    throw new Error(OFFLINE);
  }

  try {
    const result = await app.predict("/restore", { image, strength });
    return `data:image/png;base64,${result.data[0]}`;
  } catch (error) {
    throw new Error(error?.message || "Restoration failed.");
  }
}

export const restorePhoto =
  import.meta.env.VITE_BACKEND === "gradio"
    ? restoreWithGradio
    : restoreWithFlask;
