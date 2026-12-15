import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Docker serves a standalone server; the desktop app (Tauri) bundles a static export.
  // (`tauri build` sets TAURI_ENV_PLATFORM for its frontend build.)
  output: process.env.TAURI_ENV_PLATFORM || process.env.NOVA_STATIC_EXPORT === "1" ? "export" : "standalone",
  reactStrictMode: true,
};

export default nextConfig;
